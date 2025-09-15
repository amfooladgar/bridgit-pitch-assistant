import requests

payload = {
    "user_id": "u_ali",
    "name": "Ali",
    "role": "Founder-Engineer (Cloud/ML)",
    "skills": ["Kubernetes","LLMs","Predictive modeling"],
    "goal": "connect with healthtech investors",
    "sector": "HealthTech",
    "event": "NYC HealthTech Meetup",
    "length": "one-liner",
    "style": "confident"
}

print("POST /pitch ...")
r = requests.post("http://127.0.0.1:8000/pitch", json=payload, timeout=30)
print(r.status_code, r.text)
