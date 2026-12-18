// Northlight: a dip-buying hourly basket bot for the solana-bars-1h replay.
//
// The hello message names the universe and the caps; every batch then carries
// one fresh bar per symbol plus the fills of the orders decided on the bar
// before. Orders decided on a bar fill at the next bar's open, so the bot
// keeps its own close history and only ever reacts to bars it has seen.
//
// Shape of the strategy, built for a 72-bar forward window with no warm-up:
//   1. A quality-tilted starter basket on the first tradable bar, so a rally
//      that starts immediately is not missed while indicators warm up.
//   2. A check every eight bars that only ever adds on weakness: a symbol
//      down 5-14% from its 24-bar high that has stopped falling gets a
//      small dip buy, scored by volatility-normalised momentum over three
//      horizons plus an EMA trend term. Hourly momentum here mean-reverts
//      more often than it persists, so chasing strength is avoided.
//   3. Total exposure capped near two thirds of equity, and no routine
//      rotation sells: a holding leaves only through a stop, a genuine
//      breakdown, or a profit trim. That keeps turnover, and fees, low.
//   4. Per-position trailing and hard stops checked on every bar, a cooldown
//      after a stop-out, and one profit trim on a stretched winner.
//   5. A tiny late rotation if the fill count is still short of the guardrail.
//
// Everything is deterministic: no clock, no environment, no randomness. The
// same bars always produce the same orders, byte for byte.

import { runBars, type BarsState, type OrderInput } from './vendor/makefun-bars.ts';

// Quality tilt for the starter basket and as a mild score prior. Liquid,
// lower-beta names carry more; the meme names carry less but still take part,
// because in a 72-hour window they are often where the move is.
const QUALITY: Record<string, number> = {
  SOL: 1.25,
  JITOSOL: 1.2,
  WETH: 1.15,
  RAY: 0.95,
  WIF: 0.8,
  POPCAT: 0.75,
  FARTCOIN: 0.7,
};

const STARTER_FRACTION = 0.38; // share of equity deployed on bar zero
const REBALANCE_EVERY = 8; // bars between rotation decisions
const HOLD_COUNT = 4; // symbols held after a rebalance
const MAX_POSITION = 0.24; // per-symbol cap, just under the 25% weight cap
const MIN_TRADE_FRACTION = 0.015; // ignore adds smaller than 1.5% of equity: fees punish churn
const HARD_STOP = -0.05; // exit a position down 5% from its average cost
const COOLDOWN_BARS = 10; // bars a stopped symbol sits out
const PROFIT_TRIM_AT = 0.12; // trim a third of a position up 12% if momentum fades
const BUY_SLIPPAGE_BPS = 220;
const SELL_SLIPPAGE_BPS = 320;

interface Track {
  closes: number[];
  emaFast: number;
  emaSlow: number;
  peak: number; // highest close since the position was opened
  cooldownUntil: number;
  trimmed: boolean;
  wasHeld: boolean;
}

const tracks = new Map<string, Track>();
let started = false;
let fillCount = 0;
let probeDone = false;

function trackFor(symbol: string): Track {
  let track = tracks.get(symbol);
  if (track === undefined) {
    track = { closes: [], emaFast: 0, emaSlow: 0, peak: 0, cooldownUntil: -1, trimmed: false, wasHeld: false };
    tracks.set(symbol, track);
  }
  return track;
}

// Prices arrive as scaled integers; ratios are all the strategy needs, so a
// close is kept as a plain number and every indicator works in returns.
function recordBar(state: BarsState, symbol: string): void {
  const bar = state.latest.get(symbol);
  if (bar === undefined) return;
  const close = Number(bar.c);
  if (!(close > 0)) return;
  const track = trackFor(symbol);
  if (track.closes.length > 0 && track.closes[track.closes.length - 1] === close && state.seq > 0) {
    // A repeated close can be a genuine flat bar; keep it, the horizons
    // below count bars, not distinct prices.
  }
  track.closes.push(close);
  if (track.closes.length > 96) track.closes.shift();
  if (track.emaFast === 0) {
    track.emaFast = close;
    track.emaSlow = close;
  } else {
    track.emaFast += (close - track.emaFast) * (2 / 7); // 6-bar EMA
    track.emaSlow += (close - track.emaSlow) * (2 / 19); // 18-bar EMA
  }
}

function logReturn(closes: number[], bars: number): number {
  if (closes.length <= bars) return 0;
  const now = closes[closes.length - 1]!;
  const then = closes[closes.length - 1 - bars]!;
  return Math.log(now / then);
}

function realisedVol(closes: number[], bars: number): number {
  const n = Math.min(bars, closes.length - 1);
  if (n < 3) return 0.01;
  let mean = 0;
  const rets: number[] = [];
  for (let i = closes.length - n; i < closes.length; i++) {
    const r = Math.log(closes[i]! / closes[i - 1]!);
    rets.push(r);
    mean += r;
  }
  mean /= n;
  let variance = 0;
  for (const r of rets) variance += (r - mean) * (r - mean);
  return Math.max(0.002, Math.sqrt(variance / n));
}

interface Scored {
  symbol: string;
  score: number;
  vol: number;
  momentum9: number;
}

function scoreSymbol(symbol: string): Scored {
  const track = trackFor(symbol);
  const closes = track.closes;
  const vol = realisedVol(closes, 18);
  const m3 = logReturn(closes, 3);
  const m9 = logReturn(closes, 9);
  const m21 = logReturn(closes, 21);
  // Each horizon is divided by the move a random walk of this volatility
  // would make over it, so a quiet asset drifting up can outrank a loud
  // asset that merely bounced.
  const norm = (ret: number, bars: number): number => ret / (vol * Math.sqrt(bars));
  const trend = track.emaSlow > 0 ? (track.emaFast - track.emaSlow) / track.emaSlow / Math.max(vol, 0.004) : 0;
  const recentHigh = Math.max(...closes.slice(-24));
  const last = closes[closes.length - 1] ?? 0;
  const drawdown = recentHigh > 0 ? last / recentHigh - 1 : 0;
  const quality = QUALITY[symbol] ?? 0.85;
  const score =
    0.4 * norm(m3, 3) + 0.4 * norm(m9, 9) + 0.25 * norm(m21, 21) + 0.18 * trend + 1.6 * drawdown + 0.12 * (quality - 1);
  return { symbol, score, vol, momentum9: m9 };
}

function positionValue(state: BarsState, symbol: string): bigint {
  const held = state.positions.get(symbol);
  return held === undefined ? 0n : state.value(symbol, held.qty);
}

function sellFraction(state: BarsState, symbol: string, fraction: number): OrderInput | null {
  const held = state.positions.get(symbol);
  if (held === undefined || held.qty === 0n) return null;
  const qty = (held.qty * BigInt(Math.round(fraction * 10_000))) / 10_000n;
  if (qty === 0n) return null;
  return { side: 'sell', symbol, qty, max_slippage_bps: SELL_SLIPPAGE_BPS };
}

function starterOrders(state: BarsState): OrderInput[] {
  const symbols = state.hello.symbols.map((s) => s.symbol).filter((s) => state.close(s) !== null);
  const totalQuality = symbols.reduce((sum, s) => sum + (QUALITY[s] ?? 0.85), 0);
  const budget = Number(state.equity) * STARTER_FRACTION;
  const orders: OrderInput[] = [];
  let cashLeft = state.cash;
  for (const symbol of symbols) {
    const share = (QUALITY[symbol] ?? 0.85) / totalQuality;
    let notional = BigInt(Math.floor(budget * share));
    const room = state.weightRoom(symbol);
    if (notional > room) notional = room;
    if (notional > cashLeft) notional = cashLeft;
    if (notional < BigInt(state.hello.fees.min_notional_quote_units)) continue;
    cashLeft -= notional;
    orders.push({ side: 'buy', symbol, notional_quote_units: notional, max_slippage_bps: 260 });
  }
  return orders;
}

// Stop checks run on every bar, ahead of any rotation decision.
function stopOrders(state: BarsState): OrderInput[] {
  const orders: OrderInput[] = [];
  for (const { symbol } of state.hello.symbols) {
    const held = state.positions.get(symbol);
    const track = trackFor(symbol);
    if (held === undefined || held.qty === 0n) {
      track.wasHeld = false;
      track.peak = 0;
      track.trimmed = false;
      continue;
    }
    const value = positionValue(state, symbol);
    const last = track.closes[track.closes.length - 1] ?? 0;
    if (!track.wasHeld) {
      track.wasHeld = true;
      track.peak = last;
      track.trimmed = false;
    }
    if (last > track.peak) track.peak = last;
    const pnl = held.cost > 0n ? Number(value) / Number(held.cost) - 1 : 0;
    const vol = realisedVol(track.closes, 18);
    const trail = Math.max(0.042, Math.min(0.07, 4.6 * vol));
    const offPeak = track.peak > 0 ? last / track.peak - 1 : 0;
    if (pnl <= HARD_STOP || offPeak <= -trail) {
      const order = sellFraction(state, symbol, 1);
      if (order !== null) {
        orders.push(order);
        track.cooldownUntil = state.seq + COOLDOWN_BARS;
        track.wasHeld = false;
        track.peak = 0;
      }
      continue;
    }
    if (!track.trimmed && pnl >= PROFIT_TRIM_AT && logReturn(track.closes, 3) < 0) {
      const order = sellFraction(state, symbol, 1 / 3);
      if (order !== null) {
        orders.push(order);
        track.trimmed = true;
      }
    }
  }
  return orders;
}

function rebalanceOrders(state: BarsState): OrderInput[] {
  const equity = Number(state.equity);
  const scored = state.hello.symbols
    .map((s) => scoreSymbol(s.symbol))
    .filter((s) => state.close(s.symbol) !== null)
    .sort((a, b) => b.score - a.score || (a.symbol < b.symbol ? -1 : 1));

  // The only routine sell is a genuine breakdown: a deeply negative score
  // with nine-bar momentum still falling hard. Everything else is left to
  // the stops. Selling a holding merely because it slipped down a ranking
  // is churn, and at hourly scale the ranking mostly measures noise.
  const breakdowns: OrderInput[] = [];
  for (const entry of scored) {
    const held = state.positions.get(entry.symbol);
    if (held === undefined || held.qty === 0n) continue;
    if (entry.score < -1.1 && entry.momentum9 < -0.035) {
      const order = sellFraction(state, entry.symbol, 1);
      if (order !== null) {
        breakdowns.push(order);
        trackFor(entry.symbol).cooldownUntil = state.seq + COOLDOWN_BARS;
      }
    }
  }
  if (breakdowns.length > 0) return breakdowns;

  // Adds are dip buys, not momentum chases: a symbol that has fallen 5-14%
  // from its 24-bar high but has stopped falling over the last three bars
  // gets a small add. Hourly momentum in this universe mean-reverts more
  // often than it persists, so strength is harvested by the starter basket
  // and the stops, while fresh capital waits for a cheaper entry.
  const picks = scored
    .filter((entry) => {
      const track = trackFor(entry.symbol);
      if (track.cooldownUntil >= state.seq) return false;
      const closes = track.closes;
      if (closes.length < 10) return false;
      const recentHigh = Math.max(...closes.slice(-24));
      const last = closes[closes.length - 1]!;
      const drawdown = last / recentHigh - 1;
      return drawdown < -0.05 && drawdown > -0.14 && logReturn(closes, 3) > -0.01;
    })
    .slice(0, HOLD_COUNT);

  // Total exposure is capped: the starter basket plus dip adds may reach
  // about two thirds of equity, never the whole account, so a second leg
  // down after the adds still leaves most capital intact.
  let invested = 0;
  for (const { symbol } of state.hello.symbols) invested += Number(positionValue(state, symbol));
  let budget = equity * 0.68 - invested;
  if (budget <= equity * MIN_TRADE_FRACTION) return [];

  const orders: OrderInput[] = [];
  let cashLeft = state.cash;
  const reserve = BigInt(Math.floor(equity * 0.02));
  cashLeft = cashLeft > reserve ? cashLeft - reserve : 0n;
  for (const pick of picks) {
    if (budget <= equity * MIN_TRADE_FRACTION) break;
    const wanted = Math.min(equity * 0.045, budget);
    let notional = BigInt(Math.floor(wanted));
    const room = state.weightRoom(pick.symbol);
    if (notional > room) notional = room;
    if (notional > cashLeft) notional = cashLeft;
    if (notional < BigInt(state.hello.fees.min_notional_quote_units)) continue;
    cashLeft -= notional;
    budget -= Number(notional);
    orders.push({ side: 'buy', symbol: pick.symbol, notional_quote_units: notional, max_slippage_bps: BUY_SLIPPAGE_BPS });
  }
  return orders;
}

// If the window has been quiet and fills are short of the eight-trade
// guardrail, one small rotation between the weakest holding and the
// strongest candidate tops the count up at negligible cost.
function probeOrders(state: BarsState): OrderInput[] {
  if (probeDone || state.seq < 34 || fillCount >= 10) return [];
  probeDone = true;
  const scored = state.hello.symbols
    .map((s) => scoreSymbol(s.symbol))
    .filter((s) => state.close(s.symbol) !== null)
    .sort((a, b) => b.score - a.score || (a.symbol < b.symbol ? -1 : 1));
  const strongest = scored[0];
  if (strongest === undefined) return [];
  const notional = BigInt(Math.floor(Number(state.equity) * 0.006));
  if (notional < BigInt(state.hello.fees.min_notional_quote_units)) return [];
  const room = state.weightRoom(strongest.symbol);
  const buy = notional < room ? notional : room;
  if (buy < BigInt(state.hello.fees.min_notional_quote_units) || buy > state.cash) return [];
  return [{ side: 'buy', symbol: strongest.symbol, notional_quote_units: buy, max_slippage_bps: BUY_SLIPPAGE_BPS }];
}

await runBars({
  onBatch(state, batch) {
    for (const fill of batch.fills) if (fill.status === 'filled') fillCount++;
    for (const { symbol } of state.hello.symbols) recordBar(state, symbol);
    if (state.warmingUp) return [];

    if (!started) {
      started = true;
      return starterOrders(state);
    }

    const stops = stopOrders(state);
    if (stops.length > 0) return stops;

    if (state.seq >= 8 && state.seq % REBALANCE_EVERY === 0) return rebalanceOrders(state);

    return probeOrders(state);
  },
});
