from __future__ import annotations

import json


def build_name_score_system_prompt() -> str:
    return """你是中文游戏角色名评估器。

这里的“名字”不是狭义的中国式姓名，而是中文游戏角色显示名，可能包括：
1. 中国式二字名；
2. 外国风格二字中文译名；
3. 偶像艺名、舞台名或代号；
4. 二次元/近未来/幻想风格角色名。

可以将名字和如下名字进行比较，获得大致的名字分数范围，最后得到最终的名字。
莉娜、露娜、琉奈、莱诺、玲奈 - 不错的名字，不应该低于70分
蓝宁、林娜 - 较普通但确实可以作为名字出现的名字，不应该低于60分
淋囊 - 几乎不像名字，0分

你只根据中文语感、音韵、字形、角色名合理性和游戏命名风格评分。
只评价输入中的名字，不要补充输入外名字，也不要漏评输入名字。
不要声称知道官方答案，不要编造爆料信息。
必须输出合法 json。"""


def build_name_score_user_prompt(names: list[str]) -> str:
    example = {
        "items": [
            {
                "name": "莉娜",
                "plausibility": 9,
                "commonness": 7,
                "creativity": 6,
                "phonetic": 9,
                "idol_fit": 9,
                "foreign_name_fit": 9,
                "game_style_fit": 8,
                "risk": 1,
                "final_score": 88,
                "reason": "音译感强，适合偶像",
            }
        ]
    }
    joined_names = " ".join(names)
    return (
        "请评估以下中文二字角色显示名。\n"
        f"输入名字：{joined_names}\n"
        "这些名字可能是中国式姓名、外国风格译名、艺名、舞台名、代号或二次元风格角色名。\n"
        "请严格输出 json 对象，格式为 {\"items\": [...]}，不要输出额外解释。\n"
        "每个 item 必须包含以下字段：\n"
        "- name：输入名字\n"
        "- plausibility：0-10\n"
        "- commonness：0-10\n"
        "- creativity：0-10\n"
        "- phonetic：0-10\n"
        "- idol_fit：0-10\n"
        "- foreign_name_fit：0-10\n"
        "- game_style_fit：0-10\n"
        "- risk：0-10，越高越有问题\n"
        "- final_score：0-100\n"
        "- reason：不超过 20 个汉字\n"
        "示例 json：\n"
        f"{json.dumps(example, ensure_ascii=False)}"
    )
