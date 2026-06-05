from __future__ import annotations

import json


def build_round2_system_prompt() -> str:
    return """你是中文游戏角色名二轮精排评估器。

这里的“名字”是中文游戏角色显示名，不限于中国式姓名，可能包括：
1. 中国式二字名；
2. 外国风格中文译名；
3. 偶像艺名、舞台名或代号；
4. 二次元、近未来、幻想风格角色名。

你的任务不是判断名字是否“勉强能用”，而是判断它是否值得进入最终高潜力候选名单。

请更严格地考虑：
1. 是否像官方会采用的正式角色显示名；
2. 是否只是普通现实姓名，缺少角色辨识度；
3. 是否只是音译感强但中文观感普通；
4. 是否有偶像感、舞台感或近未来游戏角色感；
5. 是否存在土味、口语、低龄、搞笑、病弱、负面或怪异风险；
6. 是否由生僻字堆砌造成“看似特别但不自然”；
7. 是否读起来顺口、字形好看、容易被玩家接受；
8. 是否适合作为 LN 缩写对应的中文二字名。

只评估输入中的名字，不要补充输入外名字，也不要漏评输入名字。
不要声称知道官方答案。
不要编造爆料信息。
必须输出合法 json。"""


def build_round2_user_prompt(names: list[str], round1_context: dict | None = None) -> str:
    example = {
        "items": [
            {
                "name": "莉娜",
                "round2_plausibility": 9,
                "official_name_fit": 8,
                "distinctiveness": 7,
                "phonetic": 9,
                "visual_form": 8,
                "idol_fit": 9,
                "foreign_name_fit": 9,
                "game_style_fit": 8,
                "ordinary_name_penalty": 2,
                "weirdness_penalty": 1,
                "risk": 1,
                "round2_score": 88,
                "decision": "strong_keep",
                "reason": "译名感强，适合偶像",
            }
        ]
    }
    joined_names = "、".join(names)
    sections = [
        "请对以下中文二字角色显示名做第二轮精排评分。",
        f"输入名字：{joined_names}",
        (
            "这些名字可能是中国式姓名、外国风格译名、艺名、舞台名、代号，"
            "或二次元/近未来/幻想风格角色名。"
        ),
        "请更严格判断它们是否值得进入最终高潜力候选名单。",
        (
            "请严格输出 json 对象，格式为 {\"items\": [...]}，不要输出额外解释。"
        ),
        "每个 item 必须包含以下字段：",
        "- name：输入名字",
        "- round2_plausibility：0-10",
        "- official_name_fit：0-10",
        "- distinctiveness：0-10",
        "- phonetic：0-10",
        "- visual_form：0-10",
        "- idol_fit：0-10",
        "- foreign_name_fit：0-10",
        "- game_style_fit：0-10",
        "- ordinary_name_penalty：0-10，越高表示越像普通现实姓名",
        "- weirdness_penalty：0-10，越高表示越怪异、土味或生僻堆砌",
        "- risk：0-10，越高表示总体负面风险越高",
        "- round2_score：0-100",
        "- decision：只能是 strong_keep / keep / maybe / weak / reject",
        "- reason：不超过 24 个汉字",
    ]
    if round1_context:
        sections.extend(
            [
                "以下是一轮评分参考信息，只能作为参考，不要机械沿用：",
                json.dumps(round1_context, ensure_ascii=False),
            ]
        )
    sections.extend(
        [
            "示例 json：",
            json.dumps(example, ensure_ascii=False),
        ]
    )
    return "\n".join(sections)
