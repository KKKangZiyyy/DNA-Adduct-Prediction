from pathlib import Path

import pandas as pd
import streamlit as st
# from rdkit.Chem import Draw
from rdkit import Chem

from utils.prediction import (
    load_metadata,
    load_models,
    make_template,
    predict_batch_table,
    predict_single_molecule,
    required_columns,
)


BASE_DIR = Path(__file__).resolve().parent
MOLECULE_GIF = BASE_DIR / "Images" / "fenzi1.gif"


st.set_page_config(
    page_title="DNA Adduct Prediction",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)


st.markdown(
    """
    <style>
    :root {
        --blue-50: #f5fbff;
        --blue-200: #c7e6ff;
        --blue-500: #2f8fd8;
        --blue-700: #1769a8;
        --mint: #52c7b8;
        --ink: #163247;
        --muted: #5e7486;
        --line: #d7e8f5;
    }
    .stApp {
        background:
            radial-gradient(circle at top right, rgba(82, 199, 184, 0.18), transparent 32%),
            linear-gradient(180deg, #f5fbff 0%, #eaf7ff 38%, #ffffff 100%);
        color: var(--ink);
    }
    [data-testid="stSidebar"] { display: none; }
    .block-container { padding-top: 2rem; max-width: 1320px; }
    h1, h2, h3 { color: var(--ink); letter-spacing: 0; }
    .hero {
        padding: 10px 0 18px 0;
        border-bottom: 1px solid var(--line);
        margin-bottom: 18px;
    }
    .hero-title {
        font-size: 34px;
        font-weight: 760;
        color: var(--ink);
        margin: 0;
    }
    .hero-subtitle {
        color: #4d7188;
        font-size: 15px;
        margin-top: 8px;
        max-width: 900px;
    }
    .intro-shell {
        min-height: 68vh;
        display: flex;
        align-items: center;
    }
    .intro-title {
        font-size: 44px;
        line-height: 1.12;
        font-weight: 800;
        color: var(--ink);
        margin: 0 0 14px 0;
    }
    .intro-copy {
        font-size: 17px;
        line-height: 1.8;
        color: #456b83;
        max-width: 720px;
    }
    .feature-strip {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 14px;
        margin: 24px 0 18px 0;
    }
    .feature-card {
        background: rgba(255, 255, 255, 0.86);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 16px 18px;
    }
    .feature-card strong {
        display: block;
        color: var(--ink);
        font-size: 18px;
        margin-bottom: 8px;
    }
    .feature-card span {
        color: #52758d;
        font-size: 14px;
        line-height: 1.55;
    }
    .image-frame img {
        border-radius: 8px;
        border: 1px solid var(--line);
    }
    .metric-note {
        color: #2f6f97;
        font-size: 13px;
        margin-top: 8px;
    }
    .result-panel {
        border: 1px solid var(--line);
        background: #ffffff;
        border-radius: 8px;
        padding: 18px 20px;
        margin-top: 8px;
    }
    .result-positive { border-left: 5px solid #2f8fd8; }
    .result-negative { border-left: 5px solid #8193a2; }
    .prediction-label {
        font-size: 24px;
        font-weight: 760;
        color: var(--ink);
        margin-bottom: 4px;
    }
    .small-muted { color: var(--muted); font-size: 13px; }
    div.stButton > button,
    div.stDownloadButton > button {
        background: #2f8fd8;
        color: white;
        border: 1px solid #2f8fd8;
        border-radius: 8px;
        height: 42px;
        font-weight: 700;
    }
    div.stButton > button:hover,
    div.stDownloadButton > button:hover {
        background: #1769a8;
        border-color: #1769a8;
        color: white;
    }
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 12px 14px;
    }
    @media (max-width: 800px) {
        .feature-strip { grid-template-columns: 1fr; }
        .intro-title { font-size: 34px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def number_inputs(names, defaults, key_prefix, columns=2):
    values = {}
    cols = st.columns(columns)
    for i, name in enumerate(names):
        with cols[i % columns]:
            values[name] = st.number_input(
                name,
                value=float(defaults.get(name, 0.0)),
                format="%.6f",
                key=f"{key_prefix}_{name}",
            )
    return values


def read_uploaded_table(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)
    raise ValueError("仅支持 CSV 或 Excel 文件。")


def dataframe_to_csv_bytes(df):
    return df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")


predictor = load_models()
metadata = load_metadata()

if "entered_app" not in st.session_state:
    st.session_state.entered_app = False


if not st.session_state.entered_app:
    left_intro, right_intro = st.columns([1.05, 0.95], gap="large")
    with left_intro:
        st.markdown(
            """
            <div class="intro-shell">
                <div>
                    <div class="intro-title">DNA Adduct Prediction Tool</div>
                    <div class="intro-copy">
                        面向小分子 DNA 加合物形成倾向预测。系统融合基础化学性质、
                        量子化学参数与 ChemBERTa 分子表征，调用已训练的 Tri-modal
                        模型返回单分子或表格批量预测结果。
                    </div>
                    <div class="feature-strip">
                        <div class="feature-card">
                            <strong>单分子预测</strong>
                            <span>输入 SMILES 和 20 个数值特征，查看结构预览与预测结论。</span>
                        </div>
                        <div class="feature-card">
                            <strong>批量预测</strong>
                            <span>上传 CSV 或 Excel 表格，批量生成结果并下载预测文件。</span>
                        </div>
                        <div class="feature-card">
                            <strong>特征融合</strong>
                            <span>7 维基础性质、13 维量子参数和 384 维 ChemBERTa 嵌入共同参与预测。</span>
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("进入预测界面", use_container_width=True):
            st.session_state.entered_app = True
            st.rerun()

    with right_intro:
        st.markdown('<div class="image-frame">', unsafe_allow_html=True)
        if MOLECULE_GIF.exists():
            st.image(str(MOLECULE_GIF), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    st.stop()


st.markdown(
    """
    <div class="hero">
        <div class="hero-title">DNA Adduct Prediction Tool</div>
        <div class="hero-subtitle">
            使用 Tri-modal 特征融合模型，基于基础化学性质、量子化学参数和 ChemBERTa 表征预测小分子
            DNA 加合物形成倾向。
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_single, tab_batch = st.tabs(["单分子预测", "批量预测"])

with tab_single:
    left, right = st.columns([1.25, 0.85], gap="large")

    with left:
        st.subheader("分子输入")
        smiles = st.text_input("SMILES", value="CCO", placeholder="例如：CCO")

        with st.expander("基础化学性质", expanded=True):
            basic_defaults = {
                "Hydrogen Bond Donor Count": 0.0,
                "Hydrogen Bond Acceptor Count": 0.0,
                "Rotatable Bond Count": 0.0,
                "Exact Mass": 0.0,
                "Topological Polar Surface Area": 0.0,
                "Heavy Atom Count": 0.0,
                "Complexity": 0.0,
            }
            basic_values = number_inputs(predictor.basic_features, basic_defaults, "basic")

        with st.expander("量子化学参数", expanded=True):
            quantum_defaults = {
                "Total_Energy_Ha": 0.0,
                "HOMO_eV": 0.0,
                "LUMO_eV": 0.0,
                "Gap_eV": 0.0,
                "Dipole_D": 0.0,
                "Polarizability_iso_au": 0.0,
                "CHELPG_mean_abs": 0.0,
                "CHELPG_max_abs": 0.0,
                "Mulliken_mean_abs": 0.0,
                "Mulliken_max_abs": 0.0,
                "Loewdin_mean_abs": 0.0,
                "Loewdin_max_abs": 0.0,
                "Calculation_Time_sec": 0.0,
            }
            quantum_values = number_inputs(predictor.quantum_features, quantum_defaults, "quantum")

        run_prediction = st.button("开始预测", use_container_width=True)

    with right:
        st.subheader("结构预览")
        # mol = predictor.mol_from_smiles(smiles.strip()) if smiles.strip() else None
        # if mol is not None:
        #     st.image(Draw.MolToImage(mol, size=(420, 300)), use_container_width=True)
        # else:
        #     st.info("输入有效 SMILES 后会显示二维结构。")
        mol = predictor.mol_from_smiles(smiles.strip()) if smiles.strip() else None
        if mol is not None:
            try:
                from rdkit.Chem import Draw
                
                img = Draw.MolToImage(
                    mol,
                    size=(420, 300)
                )
        
                st.image(
                    img,
                    use_container_width=True
                )
        
            except Exception as e:
                st.warning(f"分子结构绘制失败: {e}")

        st.subheader("模型组成")
        c1, c2, c3 = st.columns(3)
        c1.metric("基础性质", f"{len(predictor.basic_features)} 维")
        c2.metric("量子参数", f"{len(predictor.quantum_features)} 维")
        c3.metric("ChemBERTa", "384 维")
        st.markdown(
            '<div class="metric-note">SMILES 会通过 ChemBERTa 转换为分子嵌入，并与 20 维数值特征融合。</div>',
            unsafe_allow_html=True,
        )

    if run_prediction:
        try:
            with st.spinner("正在提取 ChemBERTa 特征并预测..."):
                output = predict_single_molecule(predictor, smiles, basic_values, quantum_values)
            positive = output["final_prediction"] == 1
            panel_class = "result-positive" if positive else "result-negative"
            st.markdown(
                f"""
                <div class="result-panel {panel_class}">
                    <div class="prediction-label">{output["final_label"]}</div>
                    <div class="small-muted">
                        模型：{output["model_name"]}；方法：{output["method"]}；模型分数：{output["score"]:.6f}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        except Exception as exc:
            st.error(str(exc))

with tab_batch:
    st.subheader("批量预测")
    st.caption("上传 CSV 或 Excel 表格。每一行代表一个分子，列名需要与模板保持一致。")

    template_df = make_template(predictor)
    st.download_button(
        "下载输入模板",
        data=dataframe_to_csv_bytes(template_df),
        file_name="dna_adduct_prediction_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("上传 CSV / Excel 文件", type=["csv", "xlsx", "xls"])

    if uploaded is not None:
        try:
            input_df = read_uploaded_table(uploaded)
            st.markdown("**数据预览**")
            st.dataframe(input_df.head(10), use_container_width=True)

            missing = [col for col in required_columns(predictor) if col not in input_df.columns]
            if missing:
                st.error("字段检查未通过，缺少以下列：")
                st.write(missing)
            else:
                st.success(f"字段检查通过，共 {len(input_df)} 条记录。")

                if st.button("开始批量预测", use_container_width=True):
                    with st.spinner("正在批量提取 ChemBERTa 特征并预测..."):
                        output_df = predict_batch_table(predictor, input_df)

                    success_count = int((output_df["status"] == "success").sum())
                    failed_count = int((output_df["status"] == "failed").sum())
                    positive_count = int((output_df["prediction_code"] == 1).sum())
                    negative_count = int((output_df["prediction_code"] == -1).sum())

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("成功", success_count)
                    m2.metric("失败", failed_count)
                    m3.metric("预测阳性", positive_count)
                    m4.metric("预测阴性", negative_count)

                    st.markdown("**预测结果**")
                    st.dataframe(output_df, use_container_width=True)
                    st.download_button(
                        "下载预测结果",
                        data=dataframe_to_csv_bytes(output_df),
                        file_name="dna_adduct_batch_predictions.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
        except Exception as exc:
            st.error(str(exc))

with st.expander("部署信息", expanded=False):
    st.write(
        {
            "created_at": metadata.get("created_at"),
            "chemberta_model_name": metadata.get("chemberta_model_name"),
            "training_rows": metadata.get("training_rows"),
        }
    )
