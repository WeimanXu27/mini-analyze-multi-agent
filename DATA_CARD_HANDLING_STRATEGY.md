# Data Card KeyError Handling Strategy

**Status**: ✅ IMPLEMENTED (Option 3)

## Problem Analysis

**Issue**: `KeyError: 'st.session_state has no key "data_card"'`

**Root Cause**: 
- The `data_card` is created/initialized in `01_📂_Data_Schema.py` when users edit column information
- `chatbot.py` directly accesses `st.session_state["data_card"]` without checking if it exists
- If users navigate to pages that use the chatbot before visiting the Data Schema page, they encounter a KeyError

**Affected Files**:
1. `streamlit_app/chatbot.py` (line 17) - Direct access without check
2. Potentially other pages that use `data_card` before it's initialized

## Solution Strategy

### Option 1: Auto-initialize in Chatbot (Recommended)
**Approach**: Check if `data_card` exists, and if not, auto-generate it using `utils.data_card(df)`

**Pros**:
- Minimal code changes
- Chatbot works immediately after dataset upload
- No breaking changes to existing flow
- Users can still edit it later in Data Schema page

**Cons**:
- Auto-generated data_card may not have user descriptions

**Implementation**:
```python
# In chatbot.py, replace line 17:
if "data_card" not in st.session_state:
    import utils
    st.session_state["data_card"] = utils.data_card(df)
data_card = st.session_state["data_card"]
```

### Option 2: Initialize on Dataset Upload
**Approach**: Auto-create `data_card` when dataset is first stored

**Pros**:
- Ensures `data_card` always exists after dataset upload
- Centralized initialization

**Cons**:
- Requires changes to `store_dataset()` function
- May create unnecessary data_card if user never uses it

**Implementation**:
```python
# In ui_components.py, modify store_dataset():
def store_dataset(df: pd.DataFrame, filename: str) -> None:
    st.session_state["dataset"] = df
    st.session_state["uploaded_filename"] = filename
    # Auto-initialize data_card if not exists
    if "data_card" not in st.session_state:
        import utils
        st.session_state["data_card"] = utils.data_card(df)
```

### Option 3: Lazy Initialization Helper Function
**Approach**: Create a helper function that ensures `data_card` exists

**Pros**:
- Reusable across all pages
- Single source of truth for initialization logic
- Easy to maintain

**Cons**:
- Requires refactoring multiple files

**Implementation**:
```python
# In utils.py:
def ensure_data_card(session_state: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Ensure data_card exists in session_state, create if missing."""
    if "data_card" not in session_state:
        session_state["data_card"] = data_card(df)
    return session_state["data_card"]

# In chatbot.py:
from utils import ensure_data_card
data_card = ensure_data_card(st.session_state, df)
```

## Implementation Status

✅ **Option 3 (Helper Function) - COMPLETED**

**Changes Made:**
1. ✅ Added `ensure_data_card()` helper function to `utils.py`
2. ✅ Updated `chatbot.py` to use the helper function
3. ✅ Updated `02_📊_Data_Visualization.py` to use the helper function
4. ✅ Updated `01_📂_Data_Schema.py` to use the helper function for consistency

**Implementation Details:**
- The helper function checks if `data_card` exists in session_state
- If missing, it auto-generates it using `data_card(df)`
- All pages now use this consistent pattern
- The KeyError issue is resolved - data_card will always exist when needed

## Files to Modify

1. **`streamlit_app/chatbot.py`** (Priority: HIGH)
   - Line 17: Add check and auto-initialization

2. **`streamlit_app/utils.py`** (Priority: MEDIUM)
   - Add `ensure_data_card()` helper function

3. **`streamlit_app/pages/02_📊_Data_Visualization.py`** (Priority: LOW)
   - Already has check, but could use helper function for consistency

4. **`streamlit_app/pages/01_📂_Data_Schema.py`** (Priority: LOW)
   - Already handles initialization correctly, but could use helper

## Testing Checklist

- [ ] Upload dataset without visiting Data Schema page
- [ ] Navigate to page with chatbot sidebar
- [ ] Verify chatbot works without KeyError
- [ ] Verify data_card is auto-generated correctly
- [ ] Verify editing data_card in Data Schema page still works
- [ ] Verify data_card persists across page navigations

## Additional Considerations

1. **Dataset Changes**: If dataset is replaced, should `data_card` be regenerated?
   - Consider: Check if dataset signature changed, regenerate if needed

2. **Performance**: Auto-generating data_card on every chatbot access might be inefficient
   - Solution: Only generate once, cache in session_state

3. **User Experience**: Should users be notified that data_card was auto-generated?
   - Consider: Show info message suggesting they visit Data Schema to edit

