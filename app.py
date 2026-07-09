import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from google import genai
from google.genai import types

# 1. Page Configuration
st.set_page_config(
    page_title="Logistics Analytics Studio",
    layout="wide"
)

st.title("Global Logistics & Supply Chain Predictive Delay Engine")
st.write("Process international container transit metadata fields, isolate port congestion anomalies, and compile automated cargo rerouting directives.")

# 2. Sidebar Configuration for System Authentication
st.sidebar.header("System Authentication")
api_key = st.sidebar.text_input("Enter Gemini API Key (Starts with AIzaSy):", type="password")

st.sidebar.markdown("""
### Supply Chain Data Pipeline:
1. Fleet Ingestion: Tracks structural container route telemetry records across global corridors.
2. Congestion Isolation: Flags routes breaching historical port customs and wait metrics.
3. Distribution Charting: Maps trip distance variations against active delivery delay rates.
4. Autonomous Rerouting: AI drafts targeted supply chain mitigation dispatches.
""")

st.write("---")

# 3. Structural Supply Chain Data Generation Engine
@st.cache_data
def generate_logistics_stream():
    np.random.seed(55)
    shipment_ids = [f"SHIP-TRK-{i:04d}" for i in range(501, 521)]
    
    # Generate geographic corridors with paired route metrics
    origin_ports = [
        "Shanghai", "Singapore", "Shenzhen", "Busan", "Ningbo", 
        "Rotterdam", "Port Klang", "Antwerp", "Kaohsiung", "Hamburg",
        "Los Angeles", "Tanjung Pelepas", "Laem Chabang", "Yokohama", "Colombo",
        "Genoa", "Valencia", "Nhava Sheva", "Jeddah", "Salalah"
    ]
    
    destination_hubs = [
        "Karachi", "Gwadar", "Rotterdam", "Los Angeles", "New York",
        "London", "Dubai", "Singapore", "Sydney", "Mumbai",
        "Tokyo", "Hamburg", "Cape Town", "Santos", "Piraeus",
        "Karachi", "Jeddah", "Felixstowe", "Marseille", "Le Havre"
    ]
    
    route_distance_km = [6800, 5200, 9300, 11500, 14200, 4100, 5900, 3200, 7800, 8900,
                         9100, 4800, 6300, 12600, 3100, 5400, 6100, 7200, 4300, 9500]
    
    # Unusually large delay counts simulate severe congestion events
    delay_hours = [12, 8, 148, 19, 6, 164, 4, 15, 134, 11,
                   22, 5, 155, 18, 9, 141, 7, 14, 25, 12]
    
    cargo_valuation_usd = [240000, 180000, 950000, 310000, 140000, 890000, 420000, 210000, 760000, 510000,
                           630000, 190000, 820000, 440000, 290000, 710000, 380000, 520000, 230000, 610000]

    df = pd.DataFrame({
        "ShipmentID": shipment_ids,
        "OriginPort": origin_ports,
        "DestinationHub": destination_hubs,
        "RouteDistanceKM": route_distance_km,
        "DelayHours": delay_hours,
        "CargoValueUSD": cargo_valuation_usd
    })
    return df

logistics_df = generate_logistics_stream()

st.subheader("1. Inbound Global Intermodal Logistics Ledger")
st.write("Continuous container tracking telemetry capturing distance metrics and operational port arrival latencies:")
st.dataframe(logistics_df, width="stretch")

# 4. Feature Engineering & Supply Chain Anomaly Matrix
st.write("---")
st.subheader("2. Intermodal Delay Vectors & Bottleneck Charting")

# Define operational alert benchmarks programmatically
DELAY_ALERT_THRESHOLD = 72 # Any cargo locked down over 3 entire days indicates a critical blockage

logistics_df["TransitStatus"] = logistics_df["DelayHours"].apply(
    lambda x: "Critical Bottleneck / Delay" if x > DELAY_ALERT_THRESHOLD else "Optimal Transit Efficiency"
)

col1, col2 = st.columns([1, 1])

with col1:
    st.write("### Route Performance & Delay Mapping")
    fig = px.scatter(
        logistics_df,
        x="RouteDistanceKM",
        y="DelayHours",
        color="TransitStatus",
        size="CargoValueUSD",
        hover_data=["ShipmentID", "OriginPort", "DestinationHub"],
        title="Supply Chain Congestion Matrix (Size = Total Cargo Value USD)",
        template="plotly_dark",
        labels={"RouteDistanceKM": "Total Voyage Distance (KM)", "DelayHours": "Total Accumulated Delay (Hours)"},
        color_discrete_map={"Optimal Transit Efficiency": "#00CC96", "Critical Bottleneck / Delay": "#EF553B"}
    )
    st.plotly_chart(fig, width="stretch")

with col2:
    st.write("### Bottleneck Intervention Registry")
    congested_cargo = logistics_df[logistics_df["TransitStatus"] == "Critical Bottleneck / Delay"]
    st.write(f"Pipeline isolated **{len(congested_cargo)} high-risk freight blockages** requiring immediate logistics rerouting:")
    st.dataframe(congested_cargo, width="stretch")

# 5. Automated AI Supply Chain Mitigation Layer
st.write("---")
st.subheader("3. Autonomous Logistics Mitigation & Rerouting Hub")
st.write("Isolate a blocked container manifest record to direct AI generation of urgent operational mitigation scripts:")

selected_shipment = st.selectbox("Select high-risk freight tracking identifier:", congested_cargo["ShipmentID"].unique())
target_shipment_profile = congested_cargo[logistics_df["ShipmentID"] == selected_shipment].iloc[0]

if st.button("Formulate Supply Chain Rerouting Strategy"):
    if not api_key:
        st.error("Please provide a valid Gemini API key starting with 'AIzaSy' in the sidebar parameters layout.")
    else:
        with st.spinner("Analyzing shipping routes, parsing port density data, and compiling mitigation plans..."):
            try:
                client = genai.Client(api_key=api_key)
                
                # Bundle structured connection properties straight into prompt frameworks
                logistics_context = f"""
                You are an expert Global Supply Chain Director, Maritime Logistics Consultant, and Intermodal Risk Mitigation Architect.
                Review the following cargo transit anomaly details isolated by our data analytics pipeline:
                
                - Container Tracking Identifier: {target_shipment_profile['ShipmentID']}
                - Origin Port of Origin: {target_shipment_profile['OriginPort']}
                - Final Destination Hub: {target_shipment_profile['DestinationHub']}
                - Voyage Route Distance: {target_shipment_profile['RouteDistanceKM']} KM
                - Current Measured Port Delay: {target_shipment_profile['DelayHours']} Hours (System Flagged: Critical Bottleneck)
                - Total Insured Cargo Asset Value: ${target_shipment_profile['CargoValueUSD']:,} USD
                
                Your objective is to generate an Executive Supply Chain Rerouting, Port Mitigation, and Financial Risk Strategy.
                Your final response text must feature these explicit structural modules:
                1. Transit Breakdown Analysis: Evaluate the real-world operational and financial impact of this container being stuck for this specific duration based on its cargo value.
                2. Intermodal Rerouting Directive: Provide a clear step-by-step contingency route (e.g., alternative nearby port drop-offs, rail-freight overrides, or customs expediting channels).
                3. Port Authority Dispatch Memo: Write a brief, formal professional text dispatch intended for the port customs controller or terminal manager to request priority clearance or cargo offloading.
                
                Present your findings using clean markdown formatting and simple data table blocks without using any icons, emojis, or decorative characters.
                """
                
                response = client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=f"Generate maritime mitigation and cargo rerouting plans for tracking token: {selected_shipment}",
                    config=types.GenerateContentConfig(
                        system_instruction=logistics_context,
                        temperature=0.2
                    )
                )
                
                st.success("Targeted Logistics Contingency Strategy Formulated and Logged!")
                st.write("### AI Logistics Operations Report")
                st.markdown(response.text)
                
            except Exception as e:
                st.error(f"Logistics Inference Engine Fault: {e}")