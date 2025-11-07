import pandas as pd

def detect_column_type(df: pd.DataFrame, col: str) -> tuple[str, str]:
    """
    Detect whether a column is Measure/Category and Continuous/Discrete/Nominal/Ordinal.
    
    Args:
        df: DataFrame
        col: Column name
        
    Returns:
        tuple: (measure_or_category, continuous_discrete_nominal_ordinal)
    """
    series = df[col]
    dtype = series.dtype
    n_unique = series.nunique()
    n_total = len(series.dropna())
    
    # Check if numeric
    is_numeric = pd.api.types.is_numeric_dtype(series)
    
    if is_numeric:
        # Measure (numeric)
        measure_category = "Measure"
        
        # Check if it's float (typically continuous)
        if pd.api.types.is_float_dtype(series):
            type_detail = "Continuous"
        elif pd.api.types.is_integer_dtype(series):
            # For integers, check if it's discrete (few unique values) or continuous (many unique values)
            unique_ratio = n_unique / n_total if n_total > 0 else 0
            # Threshold: if more than 10% unique values, consider it continuous (like ID numbers)
            # Otherwise, it's discrete (like counts, categories encoded as integers)
            if unique_ratio > 0.1 or n_unique > 20:
                type_detail = "Continuous"
            else:
                type_detail = "Discrete"
        else:
            # Other numeric types default to Continuous
            type_detail = "Continuous"
    else:
        # Category (non-numeric)
        measure_category = "Category"
        
        # Check if it's boolean (treat as nominal)
        if pd.api.types.is_bool_dtype(series):
            type_detail = "Nominal"
        else:
            # Try to detect if it's ordinal
            # Check if values appear to have a natural order
            unique_vals = series.dropna().unique()
            type_detail = "Nominal"  # Default to nominal
            
            # Check if values are numeric strings that could be ordered (like ratings)
            try:
                numeric_vals = [float(str(v)) for v in unique_vals]
                if len(numeric_vals) == len(unique_vals) and len(unique_vals) <= 10:
                    # If all can be converted to numbers and there are few unique values,
                    # they might represent ordinal levels (like 1-5 rating scale)
                    type_detail = "Ordinal"
            except (ValueError, TypeError):
                # Check for common ordinal patterns in string values
                common_ordinal_patterns = [
                    ['low', 'medium', 'high'],
                    ['small', 'medium', 'large'],
                    ['poor', 'fair', 'good', 'excellent'],
                    ['first', 'second', 'third'],
                ]
                
                unique_str = [str(v).lower() for v in unique_vals]
                for pattern in common_ordinal_patterns:
                    if all(p in unique_str for p in pattern):
                        type_detail = "Ordinal"
                        break
    
    return measure_category, type_detail

def data_card(df: pd.DataFrame):
    # Auto-detect column types
    measure_category_list = []
    type_detail_list = []
    
    for col in df.columns:
        measure_category, type_detail = detect_column_type(df, col)
        measure_category_list.append(measure_category)
        type_detail_list.append(type_detail)

    data_card = {
        "Column Name": df.columns.tolist(),
        "Data Type": [str(df[col].dtype) for col in df.columns],
        "Description": [""] * len(df.columns),
        "Measure/Category": measure_category_list,
        "Continuous/Discrete/Nominal/Ordinal": type_detail_list,
    }
    data_card_df = pd.DataFrame(data_card)
    
    return data_card_df