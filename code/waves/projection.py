"""Conditional price paths. No trading signals, probabilities or dates are inferred."""
from __future__ import annotations

import pandas as pd


def _route(key, title, last, test, end, note):
    """Only test and end are reference levels. The short retracement illustrates the path."""
    steps = []
    if test is not None and test != last and test != end:
        steps = [test, round(test + 0.382 * (last - test), 2)]
    steps.append(end)
    return {"key": key, "title": title, "steps": steps, "note": note}


def _extension(st):
    leg, down = st["leg"], st["down"]
    last, extreme = st["last"][1], st["ext"]["price"]
    key, verb, test = ("down", "跌破", "前低") if down else ("up", "站上", "前高")
    ahead = [(p, label) for p, label in st["targets"]
             if p > 0 and (p < extreme if down else p > extreme)]
    if not ahead:
        if last == extreme:
            return None
        return _route(key, f"回测{test}", last, None, extreme,
                      f"若收盘{verb} {extreme:,.2f}，{leg} 浪延续。现有比例没有更远的参考位。")
    target, label = min(ahead, key=lambda item: abs(item[0] - extreme))
    return _route(key, f"{leg} 浪延伸", last, extreme, target,
                  f"若收盘{verb}{test} {extreme:,.2f}，按「{label}」量度下一处参考位。")


def _reversal(closes, st, cfg):
    leg, down = st["leg"], st["down"]
    last, extreme = st["last"][1], st["ext"]["price"]
    confirm = st["confirm_level"]
    # A reaction high formed *after* the low can test strength, but cannot confirm that low.
    since = closes.loc[st["ext"]["date"]:]
    test = round(float(since.max() if down else since.min()), 2)
    if test == last:
        test = st["turn_level"]
    if (test <= last if down else test >= last):
        test = None
    if leg == "A" and test and test >= st["top"][1]:
        test = None  # crossing the impulse top would invalidate this count
    if down and confirm and test and test >= confirm:
        test = None  # a prompt beyond the line cannot be required before confirmation
    if leg == "B":
        if not confirm or confirm >= last:
            return None
        return _route("down", "B 浪回落", last, test if test and test > confirm else None, confirm,
                      "回探 B 浪确认线。只有收盘跌破这条线，系统才转入 C 浪。")

    base = test or last
    span = st["start"]["price"] - extreme
    candidates = [(round(extreme + r * span, 2), f"收复 {leg} 浪下跌点数的 {r:.1%}")
                  for r in (0.382, 0.5, 0.618, 0.786)]
    prefix = f"先看 {test:,.2f}。" if test else ""
    if leg == "A" and confirm:
        # Draw the first B retracement beyond the actual confirmation line.
        for price, label in candidates:
            if price > max(base, confirm):
                return _route("up", "B 浪反弹假设", last, test, price,
                              f"{prefix}收盘站上 {confirm:,.2f} 后，假设 B 浪{label}。")
    if leg == "C":
        # Prefer the former fourth-wave low over a distant fallback at the B top.
        fourth = next((d for d, label in cfg["impulse"] if label == "4"), None)
        if fourth and pd.Timestamp(fourth) in closes.index:
            candidates.insert(0, (round(float(closes.loc[fourth]), 2), "回到前一轮第 4 浪的下沿"))
    for price, label in candidates:
        if base < price and (not confirm or price < confirm):
            return _route("up", "反弹走强", last, test, price,
                          f"{prefix}若反弹延续，可观察能否{label}。触及这里仍不足以确认 {leg} 浪结束。")
    if confirm and confirm > last:
        return _route("up", "回测确认线", last, test if test and test < confirm else None, confirm,
                      f"收盘站上确认线才能确认 {leg} 浪结束，触及该价仍需等待。")
    if test:
        return _route("up", "反弹试探", last, None, test, f"先观察反弹力度，尚无独立的 {leg} 浪确认线。")
    return None


def _range(closes, st):
    # Don't carry prices from a prior leg into the consolidation envelope.
    recent = closes.loc[st["ext"]["date"]:].tail(10)
    low, high = round(float(recent.min()), 2), round(float(recent.max()), 2)
    if low >= high:
        return None
    span = high - low
    near, far = low + 0.25 * span, high - 0.25 * span
    if st["last"][1] < (low + high) / 2:
        near, far = far, near
    return {"key": "range", "title": "区间整理", "band": [low, high],
            "steps": [round(p, 2) for p in (near, far, near, (low + high) / 2)],
            "note": f"沿用本浪极值以来最近 {len(recent)} 根日线的收盘区间。收盘越界后，重新评估这条路径。"}


def project(closes: pd.Series, st: dict, cfg: dict) -> dict:
    """Rebuild after every close, independently of the live / futures-estimate series."""
    if st["flags"] or st["state"] == "done":
        reason = "当前数法需要复核" if st["flags"] else "本轮 A-B-C 调整已结束"
        return {"routes": [], "rule": reason + "。等待新的浪级和起点，旧路径已停用。"}
    closes = closes.loc[:st["last"][0]]
    extension = _extension(st)
    reversal = _reversal(closes, st, cfg)
    up, down = (reversal, extension) if st["down"] else (extension, reversal)
    routes = [r for r in (up, _range(closes, st), down) if r]
    leg, confirm = st["leg"], st["confirm_level"]
    if confirm:
        cross = "站上" if st["down"] else "跌破"
        rule = f"确认 {leg} 浪结束，需要日线收盘{cross} {confirm:,.2f}。"
    elif leg == "A":
        rule = f"A 浪尚无独立确认线。收盘高于第 5 浪顶 {st['top'][1]:,.2f} 时需要重新数浪。"
    else:
        rule = f"{leg} 浪尚无独立确认线，等待新的收盘转折。"
    return {"routes": routes, "rule": rule, "confirm": confirm}
