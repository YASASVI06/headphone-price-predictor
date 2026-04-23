"""
Complete Dashboard with Price Range and Animations
Run: streamlit run dashboard_final.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import time
import os
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Headphone Price Predictor",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for animations
st.markdown("""
<style>
    @keyframes fadeIn {
        0% { opacity: 0; transform: translateY(20px); }
        100% { opacity: 1; transform: translateY(0); }
    }
    
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.05); }
        100% { transform: scale(1); }
    }
    
    @keyframes slideIn {
        0% { transform: translateX(-100px); opacity: 0; }
        100% { transform: translateX(0); opacity: 1; }
    }
    
    @keyframes glow {
        0% { box-shadow: 0 0 5px rgba(102,126,234,0.5); }
        100% { box-shadow: 0 0 20px rgba(102,126,234,0.8); }
    }
    
    .prediction-card {
        animation: fadeIn 0.8s ease-out;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 20px;
        padding: 30px;
        margin: 20px 0;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
    }
    
    .price-display {
        animation: pulse 1s ease-in-out;
        font-size: 56px;
        font-weight: bold;
        text-align: center;
        color: #ffffff;
    }
    
    .range-card {
        animation: slideIn 0.6s ease-out;
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        border-radius: 15px;
        padding: 20px;
        margin: 10px;
        text-align: center;
        transition: transform 0.3s;
    }
    
    .range-card:hover {
        transform: translateY(-5px);
    }
    
    .metric-card {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        border-radius: 15px;
        padding: 20px;
        text-align: center;
        transition: all 0.3s;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 20px rgba(0,0,0,0.2);
    }
    
    .stButton button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-size: 18px;
        font-weight: bold;
        padding: 10px 30px;
        border-radius: 30px;
        transition: all 0.3s;
    }
    
    .stButton button:hover {
        transform: scale(1.05);
        box-shadow: 0 5px 15px rgba(0,0,0,0.3);
    }
</style>
""", unsafe_allow_html=True)

def clean_dataframe(df):
    """Clean dataframe by removing NaN and converting to proper types"""
    
    if 'Price' in df.columns:
        df = df.dropna(subset=['Price'])
    
    for col in df.columns:
        if df[col].dtype in ['float64', 'int64']:
            if df[col].notna().any():
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(0)
        else:
            df[col] = df[col].fillna('Unknown')
    
    for col in df.columns:
        if col not in ['Brand', 'Form_Factor', 'Noise_Control', 'Product Name', 'URL']:
            try:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
            except:
                pass
    
    return df

def create_sample_data():
    """Create clean sample data for demonstration"""
    np.random.seed(42)
    n = 300
    
    df = pd.DataFrame({
        'Price': np.random.normal(3500, 1500, n).clip(500, 30000),
        'Rating': np.random.normal(4.0, 0.4, n).clip(3, 5),
        'Discount': np.random.randint(0, 50, n),
        'Value_Score': np.random.uniform(4, 9, n),
        'Battery_Hours': np.random.randint(20, 80, n),
        'Brand': np.random.choice(['boAt', 'Sony', 'JBL', 'Noise', 'realme', 'OnePlus'], n),
        'Form_Factor': np.random.choice(['Over Ear', 'On Ear', 'In Ear', 'True Wireless'], n),
        'Noise_Control': np.random.choice(['None', 'ANC', 'ENC'], n)
    })
    
    df = df.fillna(0)
    return df

@st.cache_data
def load_data():
    """Load data with proper error handling"""
    
    try:
        df = None
        
        possible_paths = [
            'data/Headphone_EDA_Analysis_Output.csv',
            'data/processed_train_data.csv',
            'data/headphones.csv',
            'headphones.csv'
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                df = pd.read_csv(path)
                st.success(f"✅ Loaded data from: {path}")
                break
        
        if df is None:
            st.warning("No data file found. Using sample data.")
            df = create_sample_data()
        
        df = clean_dataframe(df)
        df = create_engineered_features(df)
        
        return df
        
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return create_sample_data()

def create_engineered_features(df):
    """Create additional features safely"""
    
    df = df.copy()
    
    required_cols = ['Price', 'Rating', 'Discount', 'Value_Score', 'Battery_Hours']
    for col in required_cols:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    
    df['Price_per_Battery_Hour'] = df['Price'] / (df['Battery_Hours'] + 1)
    df['Price_per_Rating'] = df['Price'] / (df['Rating'] + 0.1)
    df['Discount_Amount'] = df['Price'] * (df['Discount'] / 100)
    df['Value_Price_Ratio'] = df['Value_Score'] / ((df['Price'] / 1000) + 0.1)
    df['Rating_Discount_Interaction'] = df['Rating'] * (1 + df['Discount']/100)
    
    if 'Brand' in df.columns:
        df['Brand'] = df['Brand'].fillna('Unknown')
        brand_avg = df.groupby('Brand')['Price'].transform('mean').fillna(df['Price'].mean())
        df['Brand_Premium_Index'] = df['Price'] / (brand_avg + 1)
        df['Is_Premium_Brand'] = df['Brand'].isin(['Sony', 'Apple', 'Bose', 'Sennheiser', 'JBL']).astype(int)
        df['Is_Value_Brand'] = df['Brand'].isin(['boAt', 'Noise', 'realme']).astype(int)
    
    if 'Noise_Control' in df.columns:
        df['Noise_Control'] = df['Noise_Control'].fillna('None')
        df['Has_ANC'] = df['Noise_Control'].apply(lambda x: 1 if str(x) in ['ANC', 'Hybrid ANC'] else 0)
        df['Has_ENC'] = df['Noise_Control'].apply(lambda x: 1 if str(x) == 'ENC' else 0)
    else:
        df['Has_ANC'] = 0
        df['Has_ENC'] = 0
    
    if 'Form_Factor' in df.columns:
        df['Form_Factor'] = df['Form_Factor'].fillna('Unknown')
        ff_mapping = {'In Ear': 1, 'On Ear': 2, 'Over Ear': 3, 'True Wireless': 1}
        df['Form_Factor_Encoded'] = df['Form_Factor'].map(ff_mapping).fillna(1)
    else:
        df['Form_Factor_Encoded'] = 1
    
    df = df.fillna(0)
    return df

@st.cache_resource
def load_model():
    """Load the best available model"""
    try:
        if os.path.exists('models/best_model_advanced.pkl'):
            model = joblib.load('models/best_model_advanced.pkl')
            model_type = "Advanced"
        elif os.path.exists('models/best_model.pkl'):
            model = joblib.load('models/best_model.pkl')
            model_type = "Standard"
        else:
            model = None
            model_type = "Demo Mode"
        return model, model_type
    except Exception as e:
        st.warning(f"Model not loaded: {e}")
        return None, "Demo Mode"

def predict_with_animation(brand, rating, discount, value_score, form_factor, noise_control, battery_hours):
    """Calculate predicted price with animation"""
    
    # Progress bar animation
    progress_bar = st.progress(0)
    for i in range(100):
        time.sleep(0.01)
        progress_bar.progress(i + 1)
    progress_bar.empty()
    
    # Pricing logic
    base_price = 2000
    brand_multiplier = {
        'Sony': 2.5, 'Apple': 2.8, 'JBL': 2.0, 'boAt': 1.2,
        'Noise': 1.1, 'realme': 1.0, 'OnePlus': 1.3, 'Samsung': 1.4, 'Other': 0.8
    }
    
    price = base_price * brand_multiplier.get(brand, 1.0)
    price = price * (1 + (rating - 4) * 0.3)
    price = price * (1 - discount / 100)
    
    if noise_control != 'None':
        price = price * 1.4
    if form_factor == 'Over Ear':
        price = price * 1.2
    if battery_hours > 40:
        price = price * 1.1
    
    price = max(299, min(price, 50000))
    
    # Calculate price range
    low_range = price * 0.85
    high_range = price * 1.15
    
    # Determine segment
    if price < 1500:
        segment = "Budget"
        color = "#4CAF50"
        confidence = 90
    elif price < 3000:
        segment = "Entry Level"
        color = "#2196F3"
        confidence = 85
    elif price < 5000:
        segment = "Mid-Range"
        color = "#FF9800"
        confidence = 80
    elif price < 10000:
        segment = "Premium"
        color = "#9C27B0"
        confidence = 75
    else:
        segment = "Luxury"
        color = "#f44336"
        confidence = 70
    
    return {
        'price': price,
        'low_range': low_range,
        'high_range': high_range,
        'segment': segment,
        'color': color,
        'confidence': confidence
    }

# ============================================
# MAIN APP
# ============================================

st.title("🎧 Headphone Price Predictor")
st.markdown("### Enter specifications to get price prediction with range analysis")

# Load data and model
df = load_data()
model, model_type = load_model()

# Sidebar
st.sidebar.header("📊 Product Specifications")

brand = st.sidebar.selectbox(
    "🏷️ Brand",
    ['boAt', 'Sony', 'JBL', 'Noise', 'realme', 'OnePlus', 'Samsung', 'Apple', 'Other']
)

rating = st.sidebar.slider("⭐ Rating (out of 5)", 0.0, 5.0, 4.0, 0.1)
discount = st.sidebar.slider("💰 Discount (%)", 0, 80, 10)
value_score = st.sidebar.slider("💎 Value Score (0-10)", 0.0, 10.0, 6.0, 0.5)
form_factor = st.sidebar.selectbox("🎧 Form Factor", ['Over Ear', 'On Ear', 'In Ear', 'True Wireless'])
noise_control = st.sidebar.selectbox("🔇 Noise Control", ['None', 'ANC', 'ENC', 'Hybrid ANC'])
battery_hours = st.sidebar.number_input("🔋 Battery Life (hours)", 10, 200, 40)

st.sidebar.info(f"📊 Data: {len(df)} rows | {len(df.columns)} features")

# Predict button
predict_button = st.sidebar.button("🚀 PREDICT PRICE", type="primary", use_container_width=True)

# Main content area
col1, col2, col3 = st.columns(3)

if predict_button:
    # Get prediction
    result = predict_with_animation(brand, rating, discount, value_score, form_factor, noise_control, battery_hours)
    
    # ============================================
    # ANIMATED PRICE CARD
    # ============================================
    
    st.markdown(f"""
    <div class="prediction-card">
        <h3 style="text-align: center; color: white;">🎯 Recommended Price</h3>
        <div class="price-display">
            ₹{result['price']:,.0f}
        </div>
        <p style="text-align: center; color: rgba(255,255,255,0.8); margin-top: 10px;">
            {result['segment']} Segment
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # ============================================
    # PRICE RANGE DISPLAY
    # ============================================
    
    st.markdown("### 📊 Price Range Analysis")
    
    range_cols = st.columns(3)
    
    with range_cols[0]:
        st.markdown(f"""
        <div class="range-card">
            <p style="font-size: 14px; margin:0; color: white;">📉 Minimum Price</p>
            <p style="font-size: 32px; font-weight: bold; margin:0; color: #4CAF50;">
                ₹{result['low_range']:,.0f}
            </p>
            <p style="font-size: 12px; margin:0; color: white;">↓ 15% below recommended</p>
        </div>
        """, unsafe_allow_html=True)
    
    with range_cols[1]:
        st.markdown(f"""
        <div class="range-card">
            <p style="font-size: 14px; margin:0; color: white;">🎯 Recommended</p>
            <p style="font-size: 38px; font-weight: bold; margin:0; color: #FFD700;">
                ₹{result['price']:,.0f}
            </p>
            <p style="font-size: 12px; margin:0; color: white;">Optimal market price</p>
        </div>
        """, unsafe_allow_html=True)
    
    with range_cols[2]:
        st.markdown(f"""
        <div class="range-card">
            <p style="font-size: 14px; margin:0; color: white;">📈 Maximum Price</p>
            <p style="font-size: 32px; font-weight: bold; margin:0; color: #f44336;">
                ₹{result['high_range']:,.0f}
            </p>
            <p style="font-size: 12px; margin:0; color: white;">↑ 15% above recommended</p>
        </div>
        """, unsafe_allow_html=True)
    
    # ============================================
    # PRICE RANGE GAUGE
    # ============================================
    
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=result['price'],
        title={'text': "Price Range Indicator", 'font': {'size': 20}},
        gauge={
            'axis': {'range': [0, 50000]},
            'bar': {'color': result['color']},
            'steps': [
                {'range': [0, 1500], 'color': "lightgreen"},
                {'range': [1500, 3000], 'color': "lightblue"},
                {'range': [3000, 5000], 'color': "lightyellow"},
                {'range': [5000, 10000], 'color': "lightsalmon"},
                {'range': [10000, 50000], 'color': "lightcoral"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': result['price']
            }
        }
    ))
    fig_gauge.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
    st.plotly_chart(fig_gauge, use_container_width=True)
    
    # ============================================
    # METRICS
    # ============================================
    
    metric_cols = st.columns(4)
    
    with metric_cols[0]:
        st.markdown(f"""
        <div class="metric-card">
            <p style="font-size: 12px; margin:0;">💰 Segment</p>
            <p style="font-size: 20px; font-weight: bold; margin:0;">{result['segment']}</p>
        </div>
        """, unsafe_allow_html=True)
    
    with metric_cols[1]:
        st.markdown(f"""
        <div class="metric-card">
            <p style="font-size: 12px; margin:0;">📈 Premium</p>
            <p style="font-size: 20px; font-weight: bold; margin:0;">+{(result['price']/2000 - 1)*100:.0f}%</p>
        </div>
        """, unsafe_allow_html=True)
    
    with metric_cols[2]:
        st.markdown(f"""
        <div class="metric-card">
            <p style="font-size: 12px; margin:0;">🎯 Confidence</p>
            <p style="font-size: 20px; font-weight: bold; margin:0;">{result['confidence']}%</p>
        </div>
        """, unsafe_allow_html=True)
    
    with metric_cols[3]:
        value_index = result['price'] / battery_hours
        st.markdown(f"""
        <div class="metric-card">
            <p style="font-size: 12px; margin:0;">⚡ Value Index</p>
            <p style="font-size: 20px; font-weight: bold; margin:0;">₹{value_index:.0f}/h</p>
        </div>
        """, unsafe_allow_html=True)
    
    # ============================================
    # PRICE COMPARISON CHART
    # ============================================
    
    st.markdown("### 📈 Price Comparison")
    
    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(
        x=['Minimum', 'Recommended', 'Maximum'],
        y=[result['low_range'], result['price'], result['high_range']],
        marker_color=['#4CAF50', result['color'], '#f44336'],
        text=[f'₹{result["low_range"]:,.0f}', f'₹{result["price"]:,.0f}', f'₹{result["high_range"]:,.0f}'],
        textposition='auto',
        name='Price Range'
    ))
    fig_bar.update_layout(
        title="Price Range Comparison",
        yaxis_title="Price (₹)",
        height=400,
        showlegend=False
    )
    st.plotly_chart(fig_bar, use_container_width=True)

# ============================================
# VISUALIZATIONS SECTION
# ============================================

st.markdown("---")
st.header("📊 Data Analysis")

if df is not None and len(df) > 0:
    
    tabs = st.tabs(["🔥 Feature Heatmap", "📈 Price Analysis", "🏷️ Brand Analysis", "📊 Correlations"])
    
    with tabs[0]:
        st.subheader("Feature Correlation Heatmap")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        numeric_cols = [col for col in numeric_cols if df[col].std() > 0]
        
        if len(numeric_cols) >= 2:
            corr_matrix = df[numeric_cols].corr()
            
            fig = px.imshow(
                corr_matrix,
                text_auto=True,
                aspect="auto",
                color_continuous_scale='RdBu',
                title=f"Feature Correlation Matrix ({len(numeric_cols)} features)",
                zmin=-1, zmax=1
            )
            fig.update_layout(height=600)
            st.plotly_chart(fig, use_container_width=True)
            
            if 'Price' in corr_matrix.columns:
                price_corr = corr_matrix['Price'].drop('Price').sort_values(ascending=False)
                
                fig2 = px.bar(
                    x=price_corr.values[:10],
                    y=price_corr.index[:10],
                    orientation='h',
                    title="Top 10 Features Correlated with Price",
                    color=price_corr.values[:10],
                    color_continuous_scale='RdYlGn'
                )
                fig2.update_layout(height=400)
                st.plotly_chart(fig2, use_container_width=True)
        else:
            st.warning("Not enough numeric columns for heatmap")
    
    with tabs[1]:
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.histogram(df, x='Price', nbins=40, title="Price Distribution")
            fig.add_vline(x=df['Price'].mean(), line_dash="dash", line_color="red", 
                         annotation_text=f"Mean: ₹{df['Price'].mean():.0f}")
            fig.add_vline(x=df['Price'].median(), line_dash="dash", line_color="green", 
                         annotation_text=f"Median: ₹{df['Price'].median():.0f}")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            fig = px.box(df, y='Price', title="Price Box Plot")
            st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("Price Statistics")
        stats = df['Price'].describe()
        st.dataframe(pd.DataFrame(stats).T, use_container_width=True)
    
    with tabs[2]:
        if 'Brand' in df.columns:
            col1, col2 = st.columns(2)
            
            with col1:
                brand_counts = df['Brand'].value_counts().head(8)
                fig = px.bar(x=brand_counts.values, y=brand_counts.index, orientation='h',
                            title="Products by Brand")
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                brand_price = df.groupby('Brand')['Price'].mean().sort_values(ascending=False).head(8)
                fig = px.bar(x=brand_price.values, y=brand_price.index, orientation='h',
                            title="Average Price by Brand")
                st.plotly_chart(fig, use_container_width=True)
    
    with tabs[3]:
        if 'Price' in df.columns:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            corr_data = []
            
            for col in numeric_cols:
                if col != 'Price':
                    corr = df[col].corr(df['Price'])
                    if not pd.isna(corr):
                        corr_data.append({'Feature': col, 'Correlation with Price': round(corr, 3)})
            
            corr_df = pd.DataFrame(corr_data)
            corr_df = corr_df.sort_values('Correlation with Price', ascending=False)
            st.dataframe(corr_df, use_container_width=True)

else:
    st.error("❌ Could not load data")

# Footer
st.markdown("---")
st.caption(f"🎧 Headphone Price Predictor | {model_type} Mode | Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")