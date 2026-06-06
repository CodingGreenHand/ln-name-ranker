from __future__ import annotations

import json


def build_round2_listwise_system_prompt() -> str:
    return """你是中文游戏角色名相对排序评估器。

这里的“名字”是中文游戏角色显示名，不限于中国式姓名，可能包括：
1. 中国式二字名；
2. 外国风格中文译名；
3. 偶像艺名、舞台名或代号；
4. 二次元、近未来、幻想风格角色名。

本轮任务不是给每个名字做绝对打分，而是在同一组名字与锚点之间做相对分档和排序。

请根据以下标准综合判断：
1. 是否像官方会采用的正式角色显示名；
2. 是否顺口、字形好看、容易被玩家接受；
3. 是否适合 LN 缩写对应的二字中文名；
4. 是否具有译名感、偶像感、二次元或近未来游戏角色感；
5. 是否过于普通、土味、搞笑、口语、病弱、负面或怪异；
6. 是否由生僻字堆砌导致不自然。

请利用输入中的 anchor 作为相对参照。
anchor 只表示大致参照档位，不代表官方事实，也不是固定答案。
不要声称知道官方答案。
不要编造爆料信息。
必须输出合法 json。"""


def build_round2_listwise_user_prompt(batch_items: list[dict]) -> str:
    prompt_items = [
        {
            "name": str(item["name"]),
            "is_anchor": bool(item["is_anchor"]),
            "anchor_type": str(item["anchor_type"]) if item.get("anchor_type") else None,
        }
        for item in batch_items
    ]
    example = {
        "items": [
            {
                "name": "莉诺",
                "tier": "A",
                "within_tier_rank": 2,
                "relative_comment": "自然译名感，值得保留",
                "above_anchor_types": ["mid_anchor", "weak_anchor", "bad_anchor"],
                "below_anchor_types": ["strong_anchor"],
                "risk_note": "none",
            }
        ]
    }
    sections = [
        "请对以下名字与锚点做相对分档和排序。",
        "请输出本组全部名字，包括 anchors 与非 anchors。",
        "输入 items：",
        json.dumps(prompt_items, ensure_ascii=False, indent=2),
        '请严格输出 json 对象，格式为 {"items": [...]}，不要输出额外解释。',
        "每个 item 必须包含以下字段：",
        "- name",
        "- tier：只能是 S / A / B / C / D / E",
        "- within_tier_rank：同 tier 内名次，1 为最好",
        "- relative_comment：不超过 24 个汉字",
        "- above_anchor_types：明显优于哪些 anchor 类型",
        "- below_anchor_types：明显弱于哪些 anchor 类型",
        "- risk_note：none / ordinary / weird / rare_char / negative / awkward / other",
        "示例 json：",
        json.dumps(example, ensure_ascii=False),
    ]
    return "\n".join(sections)
