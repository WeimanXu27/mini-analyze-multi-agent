import pandas as pd
import streamlit as st

from chatbot import chatbot_sidebar
from utils import (
    ModelingError,
    apply_cleaning_operations,
    dataset_summary_caption,
    drop_columns,
    ensure_prepared_dataset,
    perform_one_hot_encoding,
    set_prepared_dataset,
)


def display_prepared_dataset(prepared_df: pd.DataFrame) -> None:
    st.caption(dataset_summary_caption(prepared_df))
    with st.expander("📄 Preview Prepared Dataset", expanded=True):
        st.dataframe(prepared_df.head(20), width="stretch", height=400)


def render_cleaning_section(prepared_df: pd.DataFrame) -> pd.DataFrame:
    st.header("🧼 Cleaning Options")
    st.write("Apply basic cleaning operations to the prepared dataset.")

    with st.form("cleaning_options_form"):
        clean_remove_missing = st.checkbox(
            "Remove Missing Values",
            value=False,
            key="clean_remove_missing_checkbox",
        )
        clean_remove_duplicates = st.checkbox(
            "Remove Duplicates",
            value=False,
            key="clean_remove_duplicates_checkbox",
        )
        clean_standardize_names = st.checkbox(
            "Standardize Column Names",
            value=False,
            key="clean_standardize_names_checkbox",
        )
        apply_cleaning = st.form_submit_button("Apply Cleaning")

    if not apply_cleaning:
        return prepared_df

    cleaned_df = apply_cleaning_operations(
        prepared_df,
        remove_missing=clean_remove_missing,
        remove_duplicates=clean_remove_duplicates,
        standardize_names=clean_standardize_names,
    )

    set_prepared_dataset(st.session_state, cleaned_df)
    st.success("✅ Cleaning applied to the prepared dataset.")
    with st.expander("🆕 Preview of Cleaned Dataset", expanded=True):
        st.dataframe(cleaned_df.head(20), width="stretch", height=400)

    return cleaned_df


def render_encoding_section(prepared_df: pd.DataFrame) -> pd.DataFrame:
    st.header("🧬 One-Hot Encoding")
    cat_cols = prepared_df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    if not cat_cols:
        st.info("ℹ️ No categorical columns detected for one-hot encoding.")
        return prepared_df

    selected_ohe_cols = st.multiselect(
        "Select categorical columns for one-hot encoding",
        options=cat_cols,
        key="ohe_columns_multiselect",
    )
    drop_first = st.checkbox(
        "Drop first level to reduce multicollinearity",
        value=False,
        key="ohe_drop_first",
    )

    if not st.button("Apply One-Hot Encoding", key="apply_ohe_button"):
        return prepared_df

    try:
        with st.spinner("Encoding categorical features..."):
            encoded_df = perform_one_hot_encoding(
                prepared_df,
                selected_ohe_cols,
                drop_first=drop_first,
            )
        set_prepared_dataset(st.session_state, encoded_df)
        st.success(
            f"✅ One-hot encoding applied to: {', '.join(selected_ohe_cols)} "
            f"({encoded_df.shape[1]} columns total)."
        )
        return encoded_df
    except ModelingError as err:
        st.warning(f"⚠️ {err}")
        return prepared_df


def render_drop_columns_section(prepared_df: pd.DataFrame) -> pd.DataFrame:
    st.header("🧹 Drop Columns")
    st.write(
        "Remove unwanted columns from the prepared dataset. "
        "Dropped columns cannot be recovered unless you reset to the original dataset."
    )

    selected_drop_cols = st.multiselect(
        "Select columns to drop",
        options=prepared_df.columns.tolist(),
        key="drop_columns_multiselect",
    )

    if not st.button("Drop Selected Columns", key="drop_columns_button"):
        return prepared_df

    try:
        with st.spinner("Dropping columns..."):
            updated_df = drop_columns(prepared_df, selected_drop_cols)

        set_prepared_dataset(st.session_state, updated_df)
        st.success(
            f"✅ Dropped column(s): {', '.join(selected_drop_cols)}. "
            f"The prepared dataset now has {updated_df.shape[1]} columns."
        )
        with st.expander("🆕 Updated Dataset Preview"):
            st.dataframe(updated_df.head(), use_container_width=True)
        return updated_df
    except ModelingError as err:
        st.warning(f"⚠️ {err}")
        return prepared_df


def render_dataset_management(df: pd.DataFrame) -> None:
    st.header("📂 Manage Prepared Dataset")
    col_reset, col_download = st.columns([1, 1])

    with col_reset:
        if st.button("Reset to Original Dataset", type="secondary"):
            set_prepared_dataset(st.session_state, df.copy())
            st.success("🔄 Prepared dataset has been reset to the original upload.")

    with col_download:
        csv_bytes = st.session_state["prepared_dataset"].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Prepared Dataset",
            data=csv_bytes,
            file_name="prepared_dataset.csv",
            mime="text/csv",
        )


def main() -> None:
    st.session_state["page_name"] = "Data Preparation"
    st.title("🔍 Data Preparation")

    if "dataset" not in st.session_state:
        st.warning("⚠️ Please upload a dataset first in the Upload & Schema page.")
        st.stop()

    source_df = st.session_state["dataset"]
    dataset_signature = st.session_state.get("uploaded_filename", "session_dataset")

    prepared_df = ensure_prepared_dataset(st.session_state, source_df, dataset_signature)

    display_prepared_dataset(prepared_df)
    st.divider()

    prepared_df = render_cleaning_section(prepared_df)
    st.divider()

    prepared_df = render_encoding_section(prepared_df)
    st.divider()

    prepared_df = render_drop_columns_section(prepared_df)
    st.divider()

    render_dataset_management(source_df)


if __name__ == "__main__":
    main()

chatbot_sidebar()