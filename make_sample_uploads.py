# -*- coding: utf-8 -*-
"""Create a minimal set of demo Excel uploads for demo_app.py."""

from pathlib import Path

import pandas as pd


def main() -> None:
    out = Path(__file__).resolve().parent / "sample_uploads"
    out.mkdir(exist_ok=True)
    pid = "P001"

    adm_text = """2026-07-01 09:20 首次病程录
患者，男，68岁，因“咳嗽、咳痰伴发热3天”入院。既往有高血压病史10年，长期口服氨氯地平。入院查体：T 38.2℃，P 92次/分，R 20次/分，BP 138/82mmHg，神志清楚，双肺呼吸音粗，右下肺可闻及湿啰音。初步诊断：社区获得性肺炎；高血压病。拟予抗感染、化痰、退热及监测血常规、CRP、胸部CT等处理。"""

    round_text = """2026-07-03 10:00 查房记录
患者诉咳嗽较前减轻，仍有少量黄痰，无胸痛及明显气促，体温降至37.1℃。查体：双肺呼吸音粗，右下肺湿啰音较前减少。继续头孢曲松抗感染、氨溴索化痰治疗，嘱患者多饮水，复查血常规及C反应蛋白。"""

    pd.DataFrame(
        [[pid, "首次病程录", "文档内容", adm_text]],
        columns=["住院号", "文档名称", "文档段名称", "文档段内容"],
    ).to_excel(out / "admission.xlsx", index=False)

    pd.DataFrame(
        [[pid, "查房记录", "文档内容", round_text]],
        columns=["住院号", "文档名称", "文档段名称", "文档段内容"],
    ).to_excel(out / "round.xlsx", index=False)

    pd.DataFrame(
        [
            [
                pid,
                "张三",
                "2026-07-01",
                "胸部CT",
                "",
                "右下肺见斑片状渗出影，边界欠清，余肺未见明显占位。",
                "右下肺炎性改变，建议结合临床随访复查。",
            ]
        ],
        columns=["住院号", "姓名", "检查日期", "检查项目", "备用", "检查所见", "检查结论"],
    ).to_excel(out / "exam.xlsx", index=False)

    pd.DataFrame(
        [
            [pid, "张三", "2026-07-01", "血常规", "12.5 ↑", "82.0% ↑", "46 mg/L ↑"],
            [pid, "张三", "2026-07-04", "血常规", "7.8", "66.0%", "8 mg/L"],
        ],
        columns=["住院号", "姓名", "检验日期", "检验项目", "白细胞计数", "中性粒细胞百分比", "C反应蛋白"],
    ).to_excel(out / "lab.xlsx", index=False)

    print(f"Sample files written to: {out}")
    for path in sorted(out.glob("*.xlsx")):
        print(f"- {path.name}")


if __name__ == "__main__":
    main()
