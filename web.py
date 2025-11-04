"""
app.py
======
Giao diện Streamlit dự đoán giá BĐS
(Sử dụng các hàm từ all.py)
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Import từ file all.py của bạn
from all import (
    run_full_pipeline,
    basic_preprocessing,
    initial_cleaning_and_outlier_filtering,
    final_transformation_pipeline,
    inverse_transform_predictions
)

# ============================================================================
# CẤU HÌNH TRANG
# ============================================================================

st.set_page_config(
    page_title="Dự đoán giá BĐS",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 DỰ ĐOÁN GIÁ BẤT ĐỘNG SẢN")
st.markdown("---")

# ============================================================================
# LOAD DỮ LIỆU VÀ MÔ HÌNH
# ============================================================================

@st.cache_resource
def load_data_and_model():
    """Load dữ liệu và mô hình (cache để tránh load lại)"""
    
    # Thông tin MongoDB
    MONGO_CONNECTION = "mongodb+srv://vhyjjj:vhyjjj@ck.usqytco.mongodb.net/?retryWrites=true&w=majority&appName=CK"
    DB_NAME = "data"
    COLLECTION_NAME = "CK"
    
    # Load dữ liệu từ MongoDB
    with st.spinner("Đang tải dữ liệu từ MongoDB..."):
        df = run_full_pipeline(
            connection_string=MONGO_CONNECTION,
            db_name=DB_NAME,
            collection_name=COLLECTION_NAME,
            skip_crawl=True,
            skip_upload=True
        )
    
    # Preprocessing
    with st.spinner("Đang xử lý dữ liệu..."):
        df = basic_preprocessing(df)
    
    # ✅ ĐƯỜNG DẪN ĐẾN THƯ MỤC MODEL_ARTIFACTS
    model_dir = "model_artifacts"
    
    # Load model và preprocessor
    with st.spinner("Đang tải mô hình..."):
        try:
            model_path = os.path.join(model_dir, 'catboost_model.joblib')
            preprocessor_path = os.path.join(model_dir, 'preprocessor.joblib')
            
            if not os.path.exists(model_path):
                st.error("Không tìm thấy model!")
                return None, None, None

            model = joblib.load(model_path)
            preprocessor = joblib.load(preprocessor_path)
            
            st.success("Đã load model + preprocessor")
            
        except Exception as e:
            st.error(f"Lỗi: {e}")
            return None, None, None

    return df, model, preprocessor  # BỎ y_transformer

# Load dữ liệu
df_processed, model, preprocessor = load_data_and_model()

if df_processed is None:
    st.stop()

st.success(f"✅ Đã tải {len(df_processed):,} bản ghi BĐS")

# ============================================================================
# HÀM PHỤ TRỢ
# ============================================================================

def get_area_options(df, region_name, option_none="Không có thông tin"):
    """Lấy danh sách quận/huyện theo tỉnh/thành"""
    if region_name == option_none or region_name is None:
        areas = df['area_name'].dropna().unique()
    else:
        areas = df[df['region_name'] == region_name]['area_name'].dropna().unique()
    return [option_none] + sorted(areas.tolist())

def get_ward_options(df, region_name, area_name, option_none="Không có thông tin"):
    """Lấy danh sách phường/xã theo quận/huyện và tỉnh/thành"""
    df_filtered = df.copy()
    
    if region_name != option_none and region_name is not None:
        df_filtered = df_filtered[df_filtered['region_name'] == region_name]
    
    if area_name != option_none and area_name is not None:
        df_filtered = df_filtered[df_filtered['area_name'] == area_name]
    
    wards = df_filtered['ward_name'].dropna().unique()
    return [option_none] + sorted(wards.tolist())

def format_price(price):
    """Format giá tiền VNĐ"""
    if price >= 1_000_000_000:
        return f"{price/1_000_000_000:.2f} tỷ VNĐ"
    else:
        return f"{price/1_000_000:.0f} triệu VNĐ"

# ============================================================================
# SIDEBAR - THÔNG TIN
# ============================================================================

with st.sidebar:
    st.header("ℹ️ Thông tin")
    st.markdown("""
    ### Hướng dẫn sử dụng:
    1. Nhập các thông tin BĐS
    2. Các trường có (*) là bắt buộc
    3. Chọn Tỉnh/Thành → Quận/Huyện → Phường/Xã sẽ lọc động
    4. Nhấn "DỰ ĐOÁN GIÁ" để xem kết quả
    
    ### Thống kê dataset:
    """)
    st.metric("Tổng số BĐS", f"{len(df_processed):,}")
    st.metric("Số loại hình", df_processed['category_name'].nunique())
    st.metric("Số tỉnh/thành", df_processed['region_name'].nunique())
    
    st.markdown("---")
    st.markdown("© 2024 - Real Estate Price Prediction")

# ============================================================================
# FORM NHẬP LIỆU
# ============================================================================

st.header("📝 Nhập thông tin Bất động sản")

with st.form("input_form"):
    
    # Chuẩn bị options
    option_none = "Không có thông tin"
    
    opt_category = sorted(df_processed[
        df_processed['category_name'] != option_none
    ]['category_name'].dropna().unique())
    
    # ✅ Chuyển sang list trước khi thêm option_none để tránh lỗi dtype
    opt_rooms = [option_none] + sorted([str(x) for x in df_processed['rooms'].dropna().unique()])
    opt_direction = [option_none] + sorted(df_processed['direction_text'].dropna().unique().tolist())
    opt_legal = [option_none] + sorted(df_processed['legal_doc_text'].dropna().unique().tolist())
    opt_region = [option_none] + sorted(df_processed['region_name'].dropna().unique().tolist())
    
    # ========================================
    # THÔNG TIN BẮT BUỘC
    # ========================================
    st.subheader("Thông tin bắt buộc (*)")
    
    col1, col2 = st.columns(2)
    with col1:
        category_name = st.selectbox(
            "Loại hình BĐS (*)", 
            options=opt_category,
            help="Chọn loại hình bất động sản"
        )
    with col2:
        size = st.number_input(
            "Diện tích (m²) (*)", 
            min_value=1.0, 
            max_value=10000.0,
            value=50.0, 
            step=5.0,
            help="Nhập diện tích đất/nhà"
        )
    
    # ========================================
    # VỊ TRÍ (LỌC ĐỘNG)
    # ========================================
    st.subheader("Vị trí (Tùy chọn)")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        region_name = st.selectbox(
            "Tỉnh/Thành phố", 
            options=opt_region,
            help="Chọn tỉnh/thành phố"
        )
    
    with col2:
        # Lọc động quận/huyện theo tỉnh
        opt_area = get_area_options(df_processed, region_name, option_none)
        area_name = st.selectbox(
            "Quận/Huyện", 
            options=opt_area,
            help="Chọn quận/huyện (tự động lọc theo tỉnh)"
        )
    
    with col3:
        # Lọc động phường/xã theo quận và tỉnh
        opt_ward = get_ward_options(df_processed, region_name, area_name, option_none)
        ward_name = st.selectbox(
            "Phường/Xã", 
            options=opt_ward,
            help="Chọn phường/xã (tự động lọc theo quận)"
        )
    
    # ========================================
    # CHI TIẾT
    # ========================================
    st.subheader("Chi tiết (Tùy chọn)")
    
    col1, col2 = st.columns(2)
    with col1:
        width = st.number_input(
            "Chiều rộng (m)", 
            min_value=0.0, 
            max_value=1000.0,
            value=5.0, 
            step=0.5,
            help="Chiều rộng mặt tiền"
        )
        length = st.number_input(
            "Chiều dài (m)", 
            min_value=0.0, 
            max_value=1000.0,
            value=10.0, 
            step=0.5,
            help="Chiều dài đất"
        )
        rooms = st.selectbox(
            "Số phòng", 
            options=opt_rooms,
            help="Số phòng ngủ"
        )
        
    with col2:
        is_main_street = st.checkbox(
            "Mặt tiền", 
            value=False,
            help="BĐS có mặt tiền đường lớn"
        )
        direction_text = st.selectbox(
            "Hướng", 
            options=opt_direction,
            help="Hướng nhà"
        )
        legal_doc_text = st.selectbox(
            "Pháp lý", 
            options=opt_legal,
            help="Tình trạng pháp lý"
        )
    
    # Nút submit
    st.markdown("---")
    submit_button = st.form_submit_button(
        "🔮 DỰ ĐOÁN GIÁ & GỢI Ý BẤT ĐỘNG SẢN",
        use_container_width=True,
        type="primary"
    )

# ============================================================================
# XỬ LÝ KHI SUBMIT
# ============================================================================

if submit_button:
    
    st.markdown("---")
    st.header("📊 KẾT QUẢ DỰ ĐOÁN")
    
    # ========================================
    # 1. CHUẨN BỊ DỮ LIỆU ĐẦU VÀO
    # ========================================
    
    # Xử lý giá trị "Không có thông tin"
    def to_str_safe(val):
        if val is None or val == "Không có thông tin":
            return "missing"
        return str(val)
    
    # Tạo DataFrame input
    input_data = {
        'category_name': category_name,
        'size': size,
        'width': width if width > 0 else None,
        'length': length if length > 0 else None,
        'rooms': float(rooms) if rooms != option_none and str(rooms).replace('.','').isdigit() else None,
        'direction_text': to_str_safe(direction_text),
        'legal_doc_text': to_str_safe(legal_doc_text),
        'region_name': to_str_safe(region_name),
        'area_name': to_str_safe(area_name),
        'ward_name': to_str_safe(ward_name),
        'direction': to_str_safe(direction_text),
        'property_legal_document': to_str_safe(legal_doc_text),
        'is_main_street': 1.0 if is_main_street else 0.0,
        # ✅ Thêm các cột còn thiếu (giá trị mặc định)
        'number_of_images': 0,  # Không có ảnh
        # 'direction': process_value(direction_text),  # Giống direction_text
        'status': None,  # Không có thông tin trạng thái
        # 'property_legal_document': process_value(legal_doc_text),  # Giống legal_doc_text
        'price_million_per_m2': None,  # Sẽ được tính sau khi dự đoán
        'legal_doc_encoded': None,  # Sẽ được xử lý bởi preprocessor
        'list_id': None  # Không có ID
    }
    
    df_input = pd.DataFrame([input_data])
    
    # Hiển thị thông tin đã nhập
    with st.expander("📋 Xem thông tin đã nhập", expanded=False):
        st.dataframe(df_input.T, use_container_width=True)
    
    # ========================================
    # 2. DỰ ĐOÁN GIÁ
    # ========================================
    
    # try:
    #     with st.spinner("🔄 Đang dự đoán giá..."):
            
    #         # Apply preprocessor (giống như khi train)
    #         X_input_transformed = preprocessor.transform(df_input)
            
    #         # Predict (log scale)
    #         y_pred_log = model.predict(X_input_transformed)[0]
            
    #         # ✅ DEBUG: Hiển thị giá trị log
    #         st.info(f"🔍 DEBUG - Giá trị log dự đoán: {y_pred_log:.4f}")
            
    #         # Inverse transform về VNĐ
    #         y_pred_vnd = float(y_transformer.inverse_transform(np.array([y_pred_log]).reshape(-1, 1)).ravel()[0])
            
    #         # ✅ DEBUG: Hiển thị giá trị sau inverse transform
    #         st.info(f"🔍 DEBUG - Giá trị VNĐ: {y_pred_vnd:.2f}")
            
    #         # Kiểm tra giá trị hợp lệ
    #         if np.isinf(y_pred_vnd) or np.isnan(y_pred_vnd):
    #             st.error(f"❌ Lỗi: Giá dự đoán không hợp lệ (inf hoặc nan)")
    #             st.error(f"- y_pred_log = {y_pred_log}")
    #             st.error(f"- y_pred_vnd = {y_pred_vnd}")
    #             st.stop()
            
    #         # Tính giá/m²
    #         price_per_m2 = y_pred_vnd / size
            
    #     # Hiển thị kết quả
    #     st.success("✅ Dự đoán thành công!")
        
    #     col1, col2, col3 = st.columns(3)
    #     with col1:
    #         st.metric(
    #             label="💰 Giá dự đoán", 
    #             value=format_price(y_pred_vnd),
    #             help="Giá dự đoán của BĐS"
    #         )
    #     with col2:
    #         st.metric(
    #             label="📐 Giá/m²", 
    #             value=f"{price_per_m2/1_000_000:.2f} triệu/m²",
    #             help="Đơn giá trên mỗi m²"
    #         )
    #     with col3:
    #         st.metric(
    #             label="📏 Diện tích", 
    #             value=f"{size:.1f} m²",
    #             help="Tổng diện tích"
    #         )
        
    # except Exception as e:
    #     st.error(f"❌ Lỗi khi dự đoán: {e}")
    #     st.exception(e)
    #     st.stop()
    # ========================================
# 2. DỰ ĐOÁN GIÁ
# ========================================
    # === DỰ ĐOÁN GIÁ ===
try:
    with st.spinner("Đang dự đoán giá..."):
        
        # BỎ log1p(size)
        X_input = preprocessor.transform(df_input)
        y_pred_vnd = model.predict(X_input)[0]  # Giá gốc luôn
        
        if y_pred_vnd <= 0:
            st.error("Giá âm!")
            st.stop()
            
        price_per_m2 = y_pred_vnd / size

    st.success("Dự đoán thành công!")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Giá dự đoán", format_price(y_pred_vnd))
    with col2:
        st.metric("Giá/m²", f"{price_per_m2/1_000_000:.1f} triệu/m²")
    with col3:
        st.metric("Diện tích", f"{size:.1f} m²")

except Exception as e:
    st.error(f"Lỗi: {e}")
    # ========================================
    # 3. GỢI Ý BẤT ĐỘNG SẢN TƯƠNG TỰ
    # ========================================
    
    st.markdown("---")
    st.subheader("🏘️ Gợi ý Bất động sản tương tự (Top 5)")
    
    with st.spinner("🔍 Đang tìm BĐS tương tự..."):
        
        # Bắt đầu với toàn bộ dataset
        df_suggest = df_processed.copy()
        
        # Lọc theo loại hình và diện tích (±20%)
        df_suggest = df_suggest[
            (df_suggest['category_name'] == category_name) &
            (df_suggest['size'] >= size * 0.8) &
            (df_suggest['size'] <= size * 1.2)
        ]
        
        # Lọc theo các trường tùy chọn
        if region_name != option_none:
            df_suggest = df_suggest[df_suggest['region_name'] == region_name]
        if area_name != option_none:
            df_suggest = df_suggest[df_suggest['area_name'] == area_name]
        if ward_name != option_none:
            df_suggest = df_suggest[df_suggest['ward_name'] == ward_name]
        if rooms != option_none:
            df_suggest = df_suggest[df_suggest['rooms'] == rooms]
        if direction_text != option_none:
            df_suggest = df_suggest[df_suggest['direction_text'] == direction_text]
        if legal_doc_text != option_none:
            df_suggest = df_suggest[df_suggest['legal_doc_text'] == legal_doc_text]
        
        # Lọc mặt tiền
        df_suggest = df_suggest[df_suggest['is_main_street'] == (1.0 if is_main_street else 0.0)]
    
    # Hiển thị kết quả
    if df_suggest.empty:
        st.warning("⚠️ Không tìm thấy BĐS nào khớp chính xác. Đang hiển thị BĐS gần nhất...")
        
        # Fallback: Lọc theo category và region
        df_fallback = df_processed[df_processed['category_name'] == category_name]
        if region_name != option_none:
            df_fallback = df_fallback[df_fallback['region_name'] == region_name]
        
        # Tính độ chênh lệch diện tích
        df_fallback = df_fallback.copy()
        df_fallback['size_diff'] = abs(df_fallback['size'] - size)
        df_fallback = df_fallback.sort_values('size_diff').head(5)
        
        # Format hiển thị
        df_display = df_fallback.copy()
        df_display['Giá'] = df_display['price'].apply(format_price)
        df_display['Giá/m² (triệu)'] = (df_display['price'] / df_display['size'] / 1_000_000).round(2)
        
        st.dataframe(
            df_display[[
                'Giá', 'size', 'Giá/m² (triệu)', 'region_name', 'area_name', 
                'rooms', 'direction_text', 'legal_doc_text', 'is_main_street'
            ]].rename(columns={
                'size': 'Diện tích (m²)',
                'region_name': 'Tỉnh/Thành',
                'area_name': 'Quận/Huyện',
                'rooms': 'Số phòng',
                'direction_text': 'Hướng',
                'legal_doc_text': 'Pháp lý',
                'is_main_street': 'Mặt tiền'
            }),
            use_container_width=True,
            hide_index=True
        )
        
    else:
        st.success(f"✅ Tìm thấy {len(df_suggest):,} BĐS tương tự")
        
        # Tính độ chênh lệch giá so với dự đoán
        df_suggest = df_suggest.copy()
        df_suggest['price_diff'] = abs(df_suggest['price'] - y_pred_vnd)
        df_suggest = df_suggest.sort_values('price_diff').head(5)
        
        # Format hiển thị
        df_display = df_suggest.copy()
        df_display['Giá'] = df_display['price'].apply(format_price)
        df_display['Giá/m² (triệu)'] = (df_display['price'] / df_display['size'] / 1_000_000).round(2)
        df_display['Chênh lệch'] = df_display['price_diff'].apply(lambda x: format_price(x))
        
        st.dataframe(
            df_display[[
                'Giá', 'size', 'Giá/m² (triệu)', 'Chênh lệch',
                'region_name', 'area_name', 'ward_name',
                'rooms', 'direction_text', 'legal_doc_text', 'is_main_street'
            ]].rename(columns={
                'size': 'Diện tích (m²)',
                'region_name': 'Tỉnh/Thành',
                'area_name': 'Quận/Huyện',
                'ward_name': 'Phường/Xã',
                'rooms': 'Số phòng',
                'direction_text': 'Hướng',
                'legal_doc_text': 'Pháp lý',
                'is_main_street': 'Mặt tiền'
            }),
            use_container_width=True,
            hide_index=True
        )
        
        # ========================================
        # BIỂU ĐỒ SO SÁNH GIÁ
        # ========================================
        st.markdown("### 📈 So sánh giá với BĐS tương tự")
        
        comparison_data = pd.DataFrame({
            'BĐS': ['💡 Dự đoán'] + [f'BĐS {i+1}' for i in range(len(df_suggest))],
            'Giá (tỷ VNĐ)': [y_pred_vnd/1_000_000_000] + list(df_suggest['price'].values/1_000_000_000)
        })
        
        st.bar_chart(
            comparison_data.set_index('BĐS'),
            height=400
        )

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; padding: 20px;'>
    <p style='margin: 5px;'>🏠 <b>Ứng dụng dự đoán giá Bất động sản</b></p>
    <p style='margin: 5px;'>Sử dụng mô hình CatBoost với dữ liệu từ Chợ Tốt</p>
    <p style='margin: 5px;'>© 2024 - Real Estate Price Prediction System</p>
</div>
""", unsafe_allow_html=True)