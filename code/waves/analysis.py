"""Explain the tracker's existing count using settled closes only."""
from __future__ import annotations

import pandas as pd


def structure(st: dict, cfg: dict) -> str:
    """Describe the degree being measured and keep point and percentage ratios separate."""
    leg, ext, start = st["leg"], st["ext"], st["start"]
    end, origin = ext["price"], start["price"]
    if leg == "A":
        sub = st["sub"]
        if len(sub) == 2 and origin > sub[0]["price"]:
            a, b = (p["price"] for p in sub)
            return (f"从第 5 浪顶 {origin:,.2f} 起，a 段先跌到 {a:,.2f}，b 段反弹到 {b:,.2f}，"
                    f"收复 a 段跌幅的 {(b-a)/(origin-a):.1%}。随后跌至 {end:,.2f}，"
                    f"这段下跌的点数相当于 a 段的 {(b-end)/(origin-a):.1%}。"
                    "这三段可以暂记为 A 浪内部的 a、b、c，大一级的 B 浪仍待确认。")
        return (f"从第 5 浪顶 {origin:,.2f} 到 {end:,.2f}，最大跌幅为 {abs(ext['move']):.1%}。"
                "现有摆动还不能清楚地划成 a、b、c 三段，先按 A 浪跟踪。")

    top = st["top"][1]
    a_low = next(p["price"] for p in st["pivots"] if p["label"] == "A")
    if leg == "B":
        retrace = f"收复了 A 浪跌幅的 {(end-a_low)/(top-a_low):.1%}" if top > a_low else "尚无法计算回撤比例"
        return (f"A 浪从 {top:,.2f} 跌至 {a_low:,.2f} 后，B 浪最高收于 {end:,.2f}，{retrace}。"
                "按这套数法，B 浪是调整中的反弹。只有反弹结束得到确认，才开始跟踪 C 浪。")

    relation = "已跌破" if end < a_low else "尚未跌破"
    text = f"B 浪在 {origin:,.2f} 见顶后，C 浪最低收于 {end:,.2f}，{relation} A 浪低点 {a_low:,.2f}。"
    if top > a_low:
        if cfg["measure"] == "percent":
            text += (f"从各自的起点算，A 浪跌了 {1-a_low/top:.1%}，C 浪跌了 {1-end/origin:.1%}。"
                     "即使两段跌幅相同，也需要价格转折来确认见底。")
        else:
            text += f"按点数计算，C 浪的跌幅是 A 浪的 {(origin-end)/(top-a_low):.1%}。"
    if not st["sub"]:
        text += "日线上还分不清 C 浪内部的五个子浪。"
    return text


def reaction(closes: pd.Series, st: dict, cfg: dict) -> tuple[str, str]:
    """A turn is latched from the extreme. Separate its first occurrence from today's strength."""
    leg, down, ext = st["leg"], st["down"], st["ext"]
    path = closes.loc[ext["date"]:]
    base, last = float(path.iloc[0]), float(path.iloc[-1])
    peak_day = path.idxmax() if down else path.idxmin()
    peak = float(path.loc[peak_day])
    move, point = ("反弹", "低点") if down else ("回落", "高点")
    if peak == base:
        return (f"{leg} 浪仍在延续，尚未出现收盘{move}",
                f"{ext['date']} 的 {base:,.2f} 是本浪目前的收盘{point}。出现新的{point}后，初步提示线会随之重算。")

    start = f"从 {ext['date']} 的 {base:,.2f} 起，"
    first = None
    back_inside_threshold = False
    if st["turned"]:
        line = base * (1 + cfg["turn"] if down else 1 - cfg["turn"])
        hits = path >= line if down else path <= line
        first = hits.idxmax()
        back_inside_threshold = not hits.iloc[-1]
        if first != peak_day:
            start += f"{first.date()} 首次达到 {cfg['turn']:.0%} 的{move}门槛。"
        title = f"{leg} 浪{point}待确认"
    else:
        start += f"{move}尚未达到 {cfg['turn']:.0%} 的初步提示线。"
        title = f"{leg} 浪仍在延续"
    start += f"{peak_day.date()} 收于 {peak:,.2f}，最大{move}幅度为 {abs(peak/base-1):.2%}。"
    if first == peak_day:
        start += f"当天首次触发 {cfg['turn']:.0%} 的{move}提示。"
    if last == peak:
        return f"{move}幅度扩大，{title}", start
    retraced = (peak-last)/(peak-base)
    action = "回吐了反弹涨幅" if down else "收复了回落跌幅"
    remaining = abs(last/base-1)
    lead = f"{title}，{'反弹涨幅已回吐' if down else '回落跌幅已收复'} {retraced:.0%}"
    start += f"最新收盘已{action}的 {retraced:.1%}，距{point} {remaining:.2%}。"
    if back_inside_threshold:
        start += "初步提示记录的是此前的收盘，当前幅度已低于门槛。"
    return lead, start


def scenarios(st: dict, cfg: dict) -> tuple[str, str]:
    leg, down = st["leg"], st["down"]
    direction, breach = ("站上", "跌破") if down else ("跌破", "站上")
    level = st["confirm_level"]
    if level is None:
        change = "本浪尚无独立的收盘确认线。"
        if leg == "A":
            change += f"若收盘高于 5 浪顶 {st['top'][1]:,.2f}，需重新数浪。"
    else:
        if st["confirm_date"] == st["start"]["date"]:
            change = (f"从本浪起点到{'最低' if down else '最高'}收盘之间，尚无符合 {cfg['swing']:.0%} 摆动规则的反向转折，"
                      f"系统暂用 {st['start']['label']} 浪{'顶' if down else '底'}作确认线。")
        else:
            change = f"分界点是 {st['confirm_date']} 形成的 {st['confirm_what']}。"
        outcome = {"A": "确认 A 浪结束，转入 B 浪", "B": "确认 B 浪结束，转入 C 浪",
                   "C": "确认本轮 A-B-C 走完，之后仍需重新数浪"}[leg]
        change += f"日线收盘{direction} {level:,.2f}，系统才会{outcome}。"
    extreme = st["ext"]["price"]
    continuation = f"若收盘{breach} {extreme:,.2f}，{leg} 浪将延续，"
    continuation += "原来的转折提示失效。" if st["turned"] else "初步提示线随新极值重算。"
    ahead = [(v, lab) for v, lab in st["targets"] if (v < extreme if down else v > extreme)]
    if ahead:
        target, label = min(ahead, key=lambda p: abs(p[0]-extreme))
        continuation += f"按「{label}」推算的 {target:,.2f} 仅供比较，价格未必会到达或在此转向。"
    return change, continuation


def analyse(closes: pd.Series, st: dict, cfg: dict) -> dict:
    """Use the same cutoff and count as the event log, even if a live bar is supplied."""
    if st["flags"]:
        return {"title": "当前数法需要复核", "sections": [["触发原因", "。".join(st["flags"]) + "。"],
                ["如何解读", "先复核上一轮的转折点和浪级，暂不沿用原有的目标位推断下一浪。"]]}
    if st["state"] == "done":
        p = st["pivots"][-1]
        return {"title": "本轮 A-B-C 调整已确认完成", "sections": [
            ["最后一段", f"C 浪终点为 {p['date']} 的 {p['price']:,.2f}。" +
             (f"系统在 {p['confirmed_on']} 收盘后确认。" if p.get("confirmed_on") else "")],
            ["下一步", "后续上涨可能是新一轮推动浪，也可能属于更复杂的调整。需重新识别浪级，原来的 C 浪投射到此为止。"]]}
    title, recent = reaction(closes.loc[:st["last"][0]], st, cfg)
    change, continuation = scenarios(st, cfg)
    return {"title": title, "sections": [["浪形依据", structure(st, cfg)], ["转折力度", recent],
            ["怎样确认换浪", change], ["如果原走势延续", continuation]]}
