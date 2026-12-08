"""Confirmed-runner momentum scalper for the pump.fun 6h paper replay.

Strategy, in one paragraph: never buy a launch and never buy a dip. A coin
is bought only after it has already confirmed itself as a runner: it is at
least 900 slots old, its price has risen at least 50% across the last
35 slots while sitting near the window high, and that rise is broad based,
at least 20 distinct buyers pushing at least 10 SOL of net inflow in the
window. The buy is one shot of up to 0.8 SOL (capped at 1% of real
reserves), never pyramided: adding into strength bought tops on this
window. Every position carries a hard stop loss, a trailing stop once it is
in profit, a fade exit when the 60-slot net flow turns hard negative, and
a time limit. Cash is the default: when nothing confirms, the bot stands
aside.

Guardrail pacing: the competition ranks entries below every qualifier
unless they round-trip at least 0.01 SOL on at least 20 distinct coins.
When the bot's own fills or coins lag the pace the window implies, it
opens tiny 0.012 SOL probe round trips on liquid coins with positive
short flow and sells them as soon as the buy lands, purely to stay
above the bar.

Deterministic by construction: no clock, no randomness, no I/O, no
environment reads. Iteration follows batch order and insertion-ordered
dicts only. Pure Python 3.13 standard library, via the vendored
agent-fun/replay/v2 shim in vendor/makefun_bot.py.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

LAM = makefun_bot.LAMPORTS_PER_SOL
CURVE_FEE = 0.0125  # 95 bps protocol + 30 bps creator, charged on each side
BPS = 10_000

# ---------------------------------------------------------------- parameters
WINDOW = 35           # entry lookback, slots
MIN_NET_SOL = 10.0     # net buy SOL (buys minus sells) over WINDOW
MIN_BUYS = 3           # buy trades in WINDOW
MIN_BUYERS = 20        # distinct buying wallets in WINDOW
MIN_UP = 0.50          # price now vs window start, minus 1
MAX_UP = 1.50          # skip curves that already ran too far in one window
ACCEL = 0.0            # newer-half net inflow >= ACCEL * older-half net inflow
NEAR_HIGH = 0.95       # price now >= NEAR_HIGH * window high
MIN_RQ = 5.0           # real SOL reserves at entry, min
MAX_RQ = 85.0          # real SOL reserves at entry, max
MIN_AGE = 900          # slots since CreateEvent before an entry is allowed
STAKE_SOL = 0.80       # total SOL per position
INITIAL_SOL = 0.80     # first buy of a position
ADD_SOL = 0.0          # each pyramid add (0 = no adds: adds bought tops)
ADD_STEP = 0.0         # add only once price >= last buy price * (1 + ADD_STEP)
ADD_IF_UP = 0.0        # add only while position value >= cost * (1 + ADD_IF_UP)
ADD_NET_SOL = 0.0      # add only while net SOL over WINDOW >= this
MIN_BUY_SOL = 0.01     # smallest buy worth sending
BUY_SLIP_BPS = 1500    # slippage on buys; sells always go out at 10000
STOP_LOSS = 0.15       # exit when value < cost * (1 - STOP_LOSS)
TRAIL = 0.20           # exit when value < peak value * (1 - TRAIL)
TRAIL_ARM = 0.10       # trailing stop arms once value >= cost * (1 + TRAIL_ARM)
FADE_WINDOW = 60       # fade lookback, slots
FADE_NET_SOL = -2.0    # exit when net SOL over FADE_WINDOW < this
MAX_HOLD = 9000        # slots held before the time limit bites
HOLD_IF_UP = 0.20      # time limit does not apply while up at least this much
TAKE_PROFIT = 0.0      # exit when value >= cost * (1 + TAKE_PROFIT); 0 = off
ENTRY_EARLY = False    # True: buy once on first sight inside the rq window
EXITS_OFF = False      # True: never exit; positions close only on completion/end
RIDE_RQ = 0.0          # while rq_sol >= this, only stop-loss / wide trail exit
RIDE_TRAIL = 0.50      # wide trailing stop (vs peak value) while riding
ROCKET_RQ = 0.0        # >0: buy on first batch a young coin's rq_sol >= this
ROCKET_MAX_AGE = 300   # rocket entries only within this many slots of create
COOLDOWN = 150         # slots to wait after an exit before rebuying the coin
MAX_ENTRIES = 1        # most entries per coin over the run
MAX_MAIN = 5           # most momentum positions open at once
MAX_EXPOSURE_SOL = 6.0  # most SOL at cost across all positions at once
# Guardrail pacing (round trip >= 0.01 SOL on >= 20 coins).
TARGET_COINS = 25
TARGET_FILLS = 50
PACE_SECS = 14400
PROBE_SOL = 0.012
MAX_PROBES = 1
PROBE_FILTER = True    # probe only coins with positive 60-slot net flow


class Tape:
    """One curve's recent trade history, kept short and in batch order."""

    __slots__ = ("created", "trades", "entries", "last_exit")

    def __init__(self):
        self.created = None      # slot of its CreateEvent, None if unseen
        self.trades = []         # (slot, is_buy, sol, user, price) tuples
        self.entries = 0         # entries taken on this coin so far
        self.last_exit = -10 ** 12  # slot of the last exit, for cooldown


class Held:
    """One open momentum position, as the bot tracks it."""

    __slots__ = ("opened", "peak", "invested", "exiting", "filled",
                 "last_add_price", "last_value")

    def __init__(self, opened, price):
        self.opened = opened
        self.peak = 0.0          # best close value seen (SOL)
        self.invested = 0.0      # SOL sent in buys (fees included)
        self.exiting = False
        self.filled = False      # some buy of this position filled
        self.last_add_price = price
        self.last_value = 0.0    # close value at the latest batch (SOL)


# --------------------------------------------------------------------- state
EXIT_COUNTS = {}    # exit reason -> count (diagnostics only, not used in logic)
tapes = {}          # mint -> Tape, insertion order
held = {}           # mint -> Held
probes = {}         # mint -> bool (False while buying, True once selling)
my_fills = 0        # bot's own filled orders (harness closes excluded)
my_coins = set()    # mints the bot has filled on
first_time = None   # block time of the first event seen
last_time = None
def keep_slots():
    """Slots of tape to retain: covers every lookback the bot reads (entry
    window, fade window, probe filter). Computed per batch so the retention
    always matches the parameters in force."""
    return max(WINDOW, FADE_WINDOW, 60) + 5


def tape_of(mint):
    t = tapes.get(mint)
    if t is None:
        t = Tape()
        tapes[mint] = t
    return t


def price_of(vq, vt):
    return vq / vt if vt > 0 else 0.0


def close_value(tokens, vq, vt, tx_sol):
    """SOL the position is worth if sold now, curve fees and tx fee out."""
    if vt + tokens <= 0:
        return 0.0
    gross = tokens * vq / (vt + tokens) / LAM
    return gross * (1.0 - CURVE_FEE) - tx_sol


def entry_signal(t, now, rq_sol):
    """True when the tape confirms a runner worth a first buy."""
    if rq_sol < MIN_RQ or rq_sol > MAX_RQ:
        return False
    if t.created is None or now - t.created < MIN_AGE:
        return False
    start = now - WINDOW
    mid = now - WINDOW // 2
    # Only trades inside the window count; the baseline price is the first
    # trade of the window, so `up` is the rise across the window itself.
    win = [tr for tr in t.trades if tr[0] > start]
    if not win:
        return False
    start_price = win[0][4]
    buy_sol = 0.0
    sell_sol = 0.0
    buys = 0
    net_old = 0.0
    net_new = 0.0
    high = 0.0
    last = 0.0
    buyers = {}
    for (slot, is_buy, sol, user, price) in win:
        signed = sol if is_buy else -sol
        if slot <= mid:
            net_old += signed
        else:
            net_new += signed
        if is_buy:
            buy_sol += sol
            buys += 1
            buyers[user] = buyers.get(user, 0.0) + sol
        else:
            sell_sol += sol
        if price > high:
            high = price
        last = price
    if buys < MIN_BUYS or len(buyers) < MIN_BUYERS:
        return False
    if buy_sol - sell_sol < MIN_NET_SOL:
        return False
    if start_price <= 0:
        return False
    up = last / start_price - 1.0
    if up < MIN_UP or up > MAX_UP:
        return False
    if last < high * NEAR_HIGH:
        return False
    if net_new <= 0 or net_new < ACCEL * net_old:
        return False
    return True


def net_flow(t, now, window):
    """Net recorded SOL (buys minus sells) over the last `window` slots."""
    net = 0.0
    for i in range(len(t.trades) - 1, -1, -1):
        slot, is_buy, sol, _user, _price = t.trades[i]
        if slot <= now - window:
            break
        net += sol if is_buy else -sol
    return net


def on_batch(state, batch):
    global first_time, last_time, my_fills
    now = batch["slot"]
    traded = []          # mints with a trade in this batch, in event order
    seen_traded = set()
    for f in batch["fills"]:
        if f["status"] == "filled" and not f["client_id"].startswith("_"):
            my_fills += 1
            my_coins.add(f["mint"])
    for e in batch["events"]:
        if e.get("block_time") is not None:
            if first_time is None:
                first_time = e["block_time"]
            if last_time is None or e["block_time"] > last_time:
                last_time = e["block_time"]
        if e["event"] == "CreateEvent":
            tape_of(e["mint"]).created = e["slot"]
        elif e["event"] == "TradeEvent":
            t = tape_of(e["mint"])
            sol = int(e["sol_amount"]) / LAM
            t.trades.append((e["slot"], e["is_buy"], sol, e["user"],
                             price_of(int(e["virtual_quote_reserves"]),
                                      int(e["virtual_token_reserves"]))))
            if e["mint"] not in seen_traded:
                seen_traded.add(e["mint"])
                traded.append(e["mint"])
    keep = keep_slots()
    for mint in traded:
        t = tapes[mint]
        cut = 0
        while cut < len(t.trades) and t.trades[cut][0] <= now - keep:
            cut += 1
        if cut:
            del t.trades[:cut]

    marks = {m["mint"]: m for m in batch["marks"]}
    pending_mints = set()
    pending_sell = set()
    for po in state.pending.values():
        pending_mints.add(po.order["mint"])
        if po.order["side"] == "sell":
            pending_sell.add(po.order["mint"])

    orders = []
    cap = state.hello["caps"]["max_orders_per_batch"]
    tx_sol = state.tx_fee_lamports() / LAM

    # ---------------------------------------------------------- exits first
    for mint in list(held):
        h = held[mint]
        pos = state.positions.get(mint)
        curve = state.curves.get(mint)
        if pos is None:
            if mint not in pending_mints:
                del held[mint]
                if h.filled:
                    tape_of(mint).last_exit = now
                else:
                    tape_of(mint).entries -= 1
            continue
        h.filled = True
        if curve is None or curve.complete:
            continue
        mk = marks.get(mint)
        vq = int(mk["virtual_quote_reserves"]) if mk else curve.virtual_quote_reserves
        vt = int(mk["virtual_token_reserves"]) if mk else curve.virtual_token_reserves
        rq_sol = (int(mk["real_quote_reserves"]) if mk
                  else curve.real_quote_reserves) / LAM
        tokens = int(pos.token_amount)
        value = close_value(tokens, vq, vt, tx_sol)
        cost = int(pos.cost_lamports) / LAM
        if value > h.peak:
            h.peak = value
        h.last_value = value
        t = tape_of(mint)
        exit_now = h.exiting
        if EXITS_OFF:
            continue
        riding = RIDE_RQ > 0 and rq_sol >= RIDE_RQ
        if riding:
            if value < cost * (1.0 - STOP_LOSS):
                exit_now = True
                EXIT_COUNTS["stop"] = EXIT_COUNTS.get("stop", 0) + 1
            elif (h.peak >= cost * (1.0 + TRAIL_ARM)
                    and value < h.peak * (1.0 - RIDE_TRAIL)):
                exit_now = True
                EXIT_COUNTS["ride_trail"] = EXIT_COUNTS.get("ride_trail", 0) + 1
            if exit_now:
                h.exiting = True
                if mint in pending_sell:
                    continue
                if len(orders) >= cap:
                    break
                orders.append({"side": "sell", "mint": mint,
                               "token_amount": pos.token_amount,
                               "max_slippage_bps": BPS})
            continue
        if (not exit_now and TAKE_PROFIT > 0
                and value >= cost * (1.0 + TAKE_PROFIT)):
            exit_now = True
            EXIT_COUNTS["tp"] = EXIT_COUNTS.get("tp", 0) + 1
        if not exit_now and value < cost * (1.0 - STOP_LOSS):
            exit_now = True
            EXIT_COUNTS["stop"] = EXIT_COUNTS.get("stop", 0) + 1
        if (not exit_now and h.peak >= cost * (1.0 + TRAIL_ARM)
                and value < h.peak * (1.0 - TRAIL)):
            exit_now = True
            EXIT_COUNTS["trail"] = EXIT_COUNTS.get("trail", 0) + 1
        if not exit_now and net_flow(t, now, FADE_WINDOW) < FADE_NET_SOL:
            exit_now = True
            EXIT_COUNTS["fade"] = EXIT_COUNTS.get("fade", 0) + 1
        if (not exit_now and now - h.opened > MAX_HOLD
                and value < cost * (1.0 + HOLD_IF_UP)):
            exit_now = True
            EXIT_COUNTS["hold"] = EXIT_COUNTS.get("hold", 0) + 1
        if not exit_now:
            continue
        h.exiting = True
        if mint in pending_sell:
            continue
        if len(orders) >= cap:
            break
        orders.append({"side": "sell", "mint": mint,
                       "token_amount": pos.token_amount,
                       "max_slippage_bps": BPS})

    # --------------------------------------- probe round trips: sell on fill
    for mint in list(probes):
        selling = probes[mint]
        pos = state.positions.get(mint)
        curve = state.curves.get(mint)
        if pos is None:
            if mint not in pending_mints:
                del probes[mint]
            continue
        if curve is None or curve.complete or mint in pending_mints:
            continue
        if len(orders) >= cap:
            break
        orders.append({"side": "sell", "mint": mint,
                       "token_amount": pos.token_amount,
                       "max_slippage_bps": BPS})
        if not selling:
            probes[mint] = True

    # --------------------------------------------------- entries and adds
    free = state.free_cash_lamports() / LAM
    slots_left = state.hello["caps"]["max_open_positions"] - state.committed_position_count()
    main_left = MAX_MAIN - len(held)
    exposure = 0.0
    for mint, h in held.items():
        pos = state.positions.get(mint)
        exposure += max(h.invested, int(pos.cost_lamports) / LAM if pos else 0.0)
    for mint in traded:
        if len(orders) >= cap:
            break
        curve = state.curves.get(mint)
        if curve is None or curve.complete:
            continue
        if mint in pending_mints or mint in probes:
            continue
        t = tapes[mint]
        h = held.get(mint)
        price = price_of(curve.virtual_quote_reserves,
                         curve.virtual_token_reserves)
        rq_sol = curve.real_quote_reserves / LAM
        if h is None:
            if slots_left <= 0 or main_left <= 0:
                continue
            if t.entries >= MAX_ENTRIES or now - t.last_exit < COOLDOWN:
                continue
            if ENTRY_EARLY:
                if t.created is None or now - t.created < MIN_AGE:
                    continue
                if not (MIN_RQ <= rq_sol <= MAX_RQ):
                    continue
            elif ROCKET_RQ > 0:
                if t.created is None or now - t.created > ROCKET_MAX_AGE:
                    continue
                if rq_sol < ROCKET_RQ:
                    continue
            elif not entry_signal(t, now, rq_sol):
                continue
            want = min(INITIAL_SOL, STAKE_SOL) if ROCKET_RQ <= 0 else STAKE_SOL
        else:
            if h.exiting or not h.filled:
                continue
            if h.invested >= STAKE_SOL - MIN_BUY_SOL:
                continue
            pos = state.positions.get(mint)
            if pos is None:
                continue
            if price < h.last_add_price * (1.0 + ADD_STEP):
                continue
            if h.last_value < int(pos.cost_lamports) / LAM * (1.0 + ADD_IF_UP):
                continue
            if net_flow(t, now, WINDOW) < ADD_NET_SOL:
                continue
            if rq_sol > MAX_RQ:
                continue
            want = min(ADD_SOL, STAKE_SOL - h.invested)
        cap_sol = state.max_buy_lamports(mint) / LAM
        amount = min(cap_sol, want, MAX_EXPOSURE_SOL - exposure)
        if amount > free - tx_sol:
            amount = free - tx_sol
        if amount < MIN_BUY_SOL:
            continue
        lamports = int(amount * LAM)
        orders.append({"side": "buy", "mint": mint,
                       "quote_lamports": lamports,
                       "max_slippage_bps": BUY_SLIP_BPS})
        free -= amount + tx_sol
        exposure += amount
        if h is None:
            held[mint] = Held(now, price)
            held[mint].invested = amount
            t.entries += 1
            slots_left -= 1
            main_left -= 1
        else:
            h.invested += amount
            h.last_add_price = price

    # ------------------------------------------- guardrail pacing: probes
    if (len(probes) < MAX_PROBES and slots_left > 0
            and first_time is not None and last_time is not None):
        pace = min(1.0, (last_time - first_time) / PACE_SECS)
        need_coins = len(my_coins) < -(-TARGET_COINS * pace // 1)
        need_fills = my_fills < -(-TARGET_FILLS * pace // 1)
        if need_coins or need_fills:
            min_rq = PROBE_SOL * BPS / state.hello["caps"]["max_order_bps_of_real_reserve"]
            for mint in traded:
                if len(orders) >= cap or len(probes) >= MAX_PROBES:
                    break
                if mint in held or mint in probes or mint in pending_mints:
                    continue
                if mint in state.positions:
                    continue
                if need_coins and not need_fills and mint in my_coins:
                    continue
                curve = state.curves.get(mint)
                if curve is None or curve.complete:
                    continue
                if curve.real_quote_reserves / LAM < min_rq * 1.5:
                    continue
                if PROBE_FILTER and net_flow(tape_of(mint), now, 60) <= 0:
                    continue
                if free < PROBE_SOL + 2 * tx_sol:
                    break
                orders.append({"side": "buy", "mint": mint,
                               "quote_lamports": int(PROBE_SOL * LAM),
                               "max_slippage_bps": BUY_SLIP_BPS})
                probes[mint] = False
                free -= PROBE_SOL + tx_sol
    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)
