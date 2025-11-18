import streamlit as st
import pandas as pd
import pickle


# --- Load model, scaler, encoders ---
with open('flight_price_model.pkl', 'rb') as f:
    model = pickle.load(f)


with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)


with open('encoders.pkl', 'rb') as f:
    encoders = pickle.load(f)


# --- Load dataset ---
df = pd.read_csv('Clean_Dataset.csv')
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


st.title("✈️ Flight Price Predictor")


# --- User Inputs ---
source_input = st.selectbox("Source City", df['source_city'].unique())
dest_options = df[df['source_city'] == source_input]['destination_city'].unique()
destination_input = st.selectbox("Destination City", dest_options)
class_input = st.selectbox("Class", list(encoders['class'].classes_))


# --- Encode functions ---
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


    # --- Predict price using sample row with default values ---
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
        'days_left': [1]  # dummy, won't affect filtering
    })


    # Encode categorical columns safely
    for col in sample.select_dtypes(include='object').columns:
        if col in encoders:
            sample[col] = sample[col].apply(lambda x: safe_encode(encoders[col], x))
        else:
            sample[col] = 0


    # Ensure column order and scale
    X = df.drop(columns=['price'])
    sample = sample[X.columns]
    sample_scaled = scaler.transform(sample)


    # Predict
    pred_price = model.predict(sample_scaled)[0]
    st.success(f"Predicted Flight Price: ₹{round(pred_price, 2)}")


    # --- Filter dataset based on Source, Destination, Class ---
    filtered_flights = df[
        (df['source_city'] == source_input) &
        (df['destination_city'] == destination_input) &
        (df['class'] == class_input)
    ].copy()


    st.subheader("Available Flights for Your Selection")
    display_cols = ['airline','flight','source_city','destination_city','class','stops',
                    'departure_time','arrival_time','duration','price']
    st.dataframe(filtered_flights[display_cols].reset_index(drop=True))
