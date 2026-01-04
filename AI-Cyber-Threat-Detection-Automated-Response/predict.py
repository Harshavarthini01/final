import pandas as pd
import joblib
import warnings

warnings.filterwarnings("ignore")

# Load model & encoder
xgb_model = joblib.load("xgb_cyber_model.pkl")
target_encoder = joblib.load("target_encoder.pkl")

# Categorical mappings
proto_map = {"tcp": 0, "udp": 1, "icmp": 2}
service_map = {"http": 0, "ftp": 1, "smtp": 2}
state_map = {"FIN": 0, "CON": 1, "INT": 2}

# Model columns (same as training)
model_columns = [
    'dur','proto','service','state','spkts','dpkts','sbytes','dbytes',
    'rate','sload','dload','sloss','dloss','sinpkt','dinpkt','sjit','djit',
    'swin','stcpb','dtcpb','dwin','tcprtt','synack','ackdat','smean','dmean',
    'trans_depth','response_body_len','ct_src_dport_ltm','ct_dst_sport_ltm',
    'is_ftp_login','ct_ftp_cmd','ct_flw_http_mthd','is_sm_ips_ports'
]

def preprocess_record(record):
    df = pd.DataFrame([record])

    # FORCE required categorical columns (no errors possible)
    if 'proto' not in df.columns:
        df['proto'] = 0
    if 'service' not in df.columns:
        df['service'] = 0
    if 'state' not in df.columns:
        df['state'] = 0

    # Map safely
    df['proto'] = df['proto'].map(proto_map).fillna(0)
    df['service'] = df['service'].map(service_map).fillna(0)
    df['state'] = df['state'].map(state_map).fillna(0)

    # Ensure all model columns exist
    for col in model_columns:
        if col not in df.columns:
            df[col] = 0

    df = df[model_columns]
    return df
def predict_attack(record):
    df = preprocess_record(record)
    pred = xgb_model.predict(df)[0]
    prob = xgb_model.predict_proba(df).max()
    attack_label = target_encoder.inverse_transform([pred])[0]

    if attack_label in ["DoS", "Exploits", "Backdoor", "Shellcode", "Worms"]:
        response = "ALERT"
    else:
        response = "NORMAL"

    return attack_label, prob, response

def classify_severity(attack_label, probability):
    if attack_label == "Normal":
        return "LOW"

    if probability >= 0.85:
        return "CRITICAL"
    elif probability >= 0.6:
        return "HIGH"
    else:
        return "MEDIUM"

def trigger_response(severity):
    if severity == "LOW":
        return "No action needed"

    elif severity == "MEDIUM":
        return "Log event and monitor traffic"

    elif severity == "HIGH":
        return "Send alert to admin"

    elif severity == "CRITICAL":
        return "Block IP + send urgent alert"


if __name__ == "__main__":
    df = pd.read_csv("dataset/traffic.csv")
    record = df.iloc[0].to_dict()

    attack, prob, _ = predict_attack(record)

    severity = classify_severity(attack, prob)
    action = trigger_response(severity)

    print("Attack:", attack)
    print("Probability:", round(prob, 2))
    print("Severity:", severity)
    print("Triggered Response:", action)

