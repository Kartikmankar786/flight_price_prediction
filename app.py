import streamlit as st
import pandas as pd
import pickle

# --- Load model, scaler, encoders ---
with open('models/flight_price_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('models/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('models/encoders.pkl', 'rb') as f:
    encoders = pickle.load(f)

df = pd.read_csv('data/Clean_Dataset.csv')


# --- Load dataset ---

df.drop(columns=['Unnamed: 0'], inplace=True)

# --- Convert duration to minutes ---
def duration_to_minutes(x):
    x = str(x)
    if "." in x:
        h, m = x.split(".")
    else:
        h, m = x, "0"
    return int(h) * 60 + int(m)

df['duration'] = df['duration'].apply(duration_to_minutes)

# --- App Title ---
st.markdown("<h1 style='text-align: center; color: #4B0082;'>✈️ Flight Price Predictor</h1>", unsafe_allow_html=True)
st.write("---")

# --- User Inputs in columns ---
with st.container():
    col1, col2, col3 = st.columns(3)

    with col1:
        source_input = st.selectbox("Source City", df['source_city'].unique())
    with col2:
        dest_options = df[df['source_city'] == source_input]['destination_city'].unique()
        destination_input = st.selectbox("Destination City", dest_options)
    with col3:
        class_input = st.selectbox("Class", list(encoders['class'].classes_))

# --- Encode function ---
def safe_encode(encoder, value):
    if value in encoder.classes_:
        return encoder.transform([value])[0]
    else:
        return 0

# --- Search button ---
if st.button("Search Flights"):

    # Encode inputs
    source_encoded = safe_encode(encoders['source_city'], source_input)
    destination_encoded = safe_encode(encoders['destination_city'], destination_input)
    class_encoded = safe_encode(encoders['class'], class_input)

    # --- Predict price using sample row ---
    sample = pd.DataFrame({
        'airline': [df['airline'].iloc[0]],
        'flight': [df['flight'].iloc[0]],
        'source_city': [source_encoded],
        'destination_city': [destination_encoded],
        'class': [class_encoded],
        'departure_time': [df['departure_time'].iloc[0]],
        'stops': [df['stops'].iloc[0]],
        'arrival_time': [df['arrival_time'].iloc[0]],
        'duration': [df['duration'].iloc[0]],
        'days_left': [1]  # dummy
    })

    # Encode categorical columns
    for col in sample.select_dtypes(include='object').columns:
        if col in encoders:
            sample[col] = sample[col].apply(lambda x: safe_encode(encoders[col], x))
        else:
            sample[col] = 0

    # Scale
    X = df.drop(columns=['price'])
    sample = sample[X.columns]
    sample_scaled = scaler.transform(sample)

    # Predict
    pred_price = model.predict(sample_scaled)[0]
    st.success(f"💰 Predicted Flight Price: ₹{round(pred_price, 2)}")

    # --- Filter dataset ---
    filtered_flights = df[
        (df['source_city'] == source_input) &
        (df['destination_city'] == destination_input) &
        (df['class'] == class_input)
    ].copy()

    st.subheader("🛫 Available Flights")
    
    # Display in a nice table with optional expander
    with st.expander("Show Flight Details"):
        display_cols = ['airline','flight','source_city','destination_city','class','stops',
                        'departure_time','arrival_time','duration','price']
        st.dataframe(filtered_flights[display_cols].reset_index(drop=True), use_container_width=True)
