from flask import Flask, render_template, request, redirect, url_for, session, jsonify
import os, json, pickle, numpy as np
import requests
import random
from dotenv import load_dotenv
import google.generativeai as genai
import matplotlib.pyplot as plt
import io, base64, datetime



app = Flask(__name__)
app.secret_key = "supersecretkey"

USERS_FILE = "users.json"
MODEL_FILE = "match_predictor.pkl"

# ------------------ USER LOGIN / SIGNUP ------------------

def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, "r") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return {}
    return {}


def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=4)

@app.route('/', methods=['GET', 'POST'])
def login_page():
    users = load_users()

    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        action = request.form.get('action')

        if action == 'signup':
            if email in users:
                return render_template('login.html', error="User already exists!")
            users[email] = password
            save_users(users)
            session['user'] = email
            return redirect(url_for('home'))

        elif action == 'login':
            if users.get(email) == password:
                session['user'] = email
                return redirect(url_for('home'))
            else:
                return render_template('login.html', error="Invalid credentials")

    return render_template('login.html')


@app.route('/home')
def home():
    if 'user' not in session:
        return redirect(url_for('login_page'))
    return render_template('home.html')


@app.route('/about')
def about():
    if 'user' not in session:
        return redirect(url_for('login_page'))
    return render_template('about.html')


@app.route('/logout', methods=['POST'])
def logout():
    session.clear()
    return redirect(url_for('login_page'))


# ------------------ LOAD MODEL ------------------

if os.path.exists(MODEL_FILE):
    with open(MODEL_FILE, "rb") as f:
        model_data = pickle.load(f)

    model = model_data["model"]
    scaler = model_data["scaler"]
    target_encoder = model_data["target_encoder"]

    team_encoder = model_data.get("team_encoder", None)
    label_encoders = model_data.get("label_encoders", None)
else:
    model = scaler = target_encoder = team_encoder = label_encoders = None


# ------------------ TEAMS LIST ------------------

teams = ["Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton",
    "Chelsea", "Crystal Palace", "Everton", "Fulham", "Ipswich",
    "Leicester", "Liverpool", "Man City", "Man United", "Newcastle",
    "Nottingham Forest", "Southampton", "Tottenham", "West Ham", "Wolves"
]


# ------------------ HELPER ------------------

def safe_encode_team(team_name, encoder):
    """Safely encodes unseen team names."""
    if team_name not in encoder.classes_:
        new_classes = np.append(encoder.classes_, team_name)
        encoder.classes_ = new_classes
    return encoder.transform([team_name])[0]


# ------------------ PREDICT ROUTES ------------------

@app.route('/predict', methods=['GET'])
def predict():
    if 'user' not in session:
        return redirect(url_for('login_page'))
    return render_template('predict.html', teams=teams)


@app.route('/predict_result', methods=['POST'])
def predict_result():
    if 'user' not in session:
        return redirect(url_for('login_page'))

    home_team = request.form.get("home_team")
    away_team = request.form.get("away_team")
    match_date = request.form.get("match_date")

    if not home_team or not away_team:
        return render_template('predict.html', teams=teams, error="Please select both teams!")

    if home_team == away_team:
        return render_template('predict.html', teams=teams, error="Home and Away teams cannot be the same!")

    try:
        # ✅ Safe team encoding
        if team_encoder:
            home_encoded = safe_encode_team(home_team, team_encoder)
            away_encoded = safe_encode_team(away_team, team_encoder)
        else:
            home_encoded = label_encoders["HomeTeam"].transform([home_team])[0]
            away_encoded = label_encoders["AwayTeam"].transform([away_team])[0]

        # ✅ Read numeric inputs
        HS = int(request.form.get("HS", 0))
        HST = int(request.form.get("HST", 0))
        HF = int(request.form.get("HF", 0))
        HC = int(request.form.get("HC", 0))
        HY = int(request.form.get("HY", 0))
        HR = int(request.form.get("HR", 0))

        AS_ = int(request.form.get("AS", 0))
        AST = int(request.form.get("AST", 0))
        AF = int(request.form.get("AF", 0))
        AC = int(request.form.get("AC", 0))
        AY = int(request.form.get("AY", 0))
        AR = int(request.form.get("AR", 0))

        # ✅ Ensure correct order of features
        input_features = [
            home_encoded, away_encoded,
            HS, HST, HF, HC, HY, HR,
            AS_, AST, AF, AC, AY, AR
        ]

        # ✅ Scale + predict
        X_scaled = scaler.transform([input_features])
        prediction_encoded = model.predict(X_scaled)[0]
        prediction = target_encoder.inverse_transform([prediction_encoded])[0]

        # ✅ Probabilities
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_scaled)[0]
            labels = list(target_encoder.classes_)

            # Map probabilities correctly (H, D, A)
            prob_dict = {labels[i]: round(proba[i] * 100, 2) for i in range(len(labels))}

            home_pct = prob_dict.get('H', 0)
            draw_pct = prob_dict.get('D', 0)
            away_pct = prob_dict.get('A', 0)
        else:
            home_pct, draw_pct, away_pct = 33.3, 33.3, 33.3

        # ✅ Determine final result based on highest probability
        probabilities = {"Home": home_pct, "Draw": draw_pct, "Away": away_pct}
        max_key = max(probabilities, key=probabilities.get)

        if max_key == "Home":
            result_text = f"{home_team} Wins"
            win_team = home_team
        elif max_key == "Away":
            result_text = f"{away_team} Wins"
            win_team = away_team
        else:
            result_text = "Match Draw"
            win_team = "Draw"

        return render_template(
            "predict_result.html",
            home_team=home_team,
            away_team=away_team,
            match_date=match_date,
            prediction=result_text,
            home_pct=home_pct,
            draw_pct=draw_pct,
            away_pct=away_pct,
            win_team=win_team
        )

    except Exception as e:
        return render_template('predict.html', teams=teams, error=f"Error: {str(e)}")

@app.route("/team_stats", methods=["GET", "POST"])
def team_stats():
    teams = ["Arsenal", "Chelsea", "Liverpool", "Manchester City", "Manchester United",
             "Tottenham", "Newcastle", "Brighton", "Aston Villa", "West Ham"]

    team_data = None
    selected_team = None

    if request.method == "POST":
        selected_team = request.form.get("team")
        # Example data — replace this with your actual dataset logic
        stats = {
            "Arsenal": {"Wins": 22, "Losses": 4, "Draws": 8, "Goals Scored": 78, "Goals Conceded": 32},
            "Chelsea": {"Wins": 15, "Losses": 10, "Draws": 9, "Goals Scored": 62, "Goals Conceded": 44},
            "Liverpool": {"Wins": 25, "Losses": 3, "Draws": 6, "Goals Scored": 85, "Goals Conceded": 29},
            "Manchester City": {"Wins": 28, "Losses": 2, "Draws": 4, "Goals Scored": 92, "Goals Conceded": 26},
            "Manchester United": {"Wins": 18, "Losses": 9, "Draws": 7, "Goals Scored": 59, "Goals Conceded": 43},
        }
        team_data = stats.get(selected_team, None)

    return render_template("analyse_stats.html", teams=teams, team_data=team_data, selected_team=selected_team)


# ---------- ROUTE ----------
API_KEY = "c4febd47de794b488cd1d830e417bcf8"
BASE_URL = "https://api.football-data.org/v4/teams"

@app.route("/analyse_stats")
def team_stats_page():
    return render_template("analyse_stats.html")

@app.route("/api/analyse_stats")
def get_team_stats():
    team_id = request.args.get("team_id")
    if not team_id:
        return jsonify({"error": "Missing team_id"}), 400

    headers = {"X-Auth-Token": API_KEY}

    try:
        team_url = f"{BASE_URL}/{team_id}/matches?status=FINISHED"
        response = requests.get(team_url, headers=headers)

        if response.status_code != 200:
            return jsonify({"error": f"API request failed: {response.status_code}"}), response.status_code

        data = response.json()
        matches = data.get("matches", [])[-5:]

        played = len(matches)
        wins = draws = losses = goals_scored = goals_conceded = 0
        goals_last5 = []

        for match in matches:
            home_team = match["homeTeam"]["id"]
            away_team = match["awayTeam"]["id"]
            score = match["score"]["fullTime"]
            goals_for = score["home"] if home_team == int(team_id) else score["away"]
            goals_against = score["away"] if home_team == int(team_id) else score["home"]
            goals_scored += goals_for
            goals_conceded += goals_against
            goals_last5.append(goals_for)

            if goals_for > goals_against:
                wins += 1
            elif goals_for == goals_against:
                draws += 1
            else:
                losses += 1

        return jsonify({
            "played": played,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "goals_scored": goals_scored,
            "goals_conceded": goals_conceded,
            "goals_last5": goals_last5
        })

    except Exception as e:
        return jsonify({"error": str(e)})
#------------------------- FULL-TIME GOALS PREDICTION ------------------

# Dummy function to simulate goal prediction
def predict_full_time_goals(home_team, away_team):
    home_goals = random.randint(0, 4)
    away_goals = random.randint(0, 4)
    return home_goals, away_goals

@app.route("/full_time_goals", methods=["GET", "POST"])
def full_time_goals():
    teams = [
        "Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton",
        "Burnley", "Chelsea", "Crystal Palace", "Everton", "Fulham",
        "Liverpool", "Luton Town", "Manchester City", "Manchester United",
        "Newcastle United", "Nottingham Forest", "Sheffield United",
        "Tottenham Hotspur", "West Ham United", "Wolverhampton Wanderers"
    ]

    result = None
    home_goals = away_goals = None
    home_team = away_team = None

    if request.method == "POST":
        home_team = request.form["home_team"]
        away_team = request.form["away_team"]

        if home_team == away_team:
            result = "⚠️ Please select two different teams!"
        else:
            home_goals, away_goals = predict_full_time_goals(home_team, away_team)
            result = f"{home_team} {home_goals} - {away_goals} {away_team}"

    return render_template(
        "full_time_goals.html",
        teams=teams,
        result=result,
        home_team=home_team,
        away_team=away_team,
        home_goals=home_goals,
        away_goals=away_goals
    )

#............chatbot.........
# Stores multiple conversation threads

# Session-based chat storage
chat_sessions = {}  # session_id -> list of messages
session_counter = 0

@app.route("/new_session", methods=["POST"])
def new_session():
    """Start a new chat session"""
    global session_counter
    session_counter += 1
    session_id = f"session_{session_counter}"
    chat_sessions[session_id] = []
    return jsonify({"session_id": session_id})

@app.route("/add_message", methods=["POST"])
def add_message():
    """Add a message to a session"""
    data = request.json
    session_id = data.get("session_id")
    sender = data.get("sender")
    message = data.get("message")

    if session_id not in chat_sessions:
        return jsonify({"error": "Invalid session"})

    chat_sessions[session_id].append({"sender": sender, "message": message})
    return jsonify({"status": "success"})

@app.route("/get_sessions", methods=["GET"])
def get_sessions():
    sessions = [
        {
            "id": sid,
            "title": chat_sessions[sid][0]["message"] if chat_sessions[sid] else "New Chat"
        } for sid in chat_sessions
    ]
    return jsonify({"sessions": sessions})


@app.route("/get_session/<session_id>", methods=["GET"])
def get_session(session_id):
    """Return all messages for a given session"""
    messages = chat_sessions.get(session_id, [])
    return jsonify({"messages": messages})

@app.route("/delete_chat", methods=["POST"])
def delete_chat():
    data = request.json
    session_id = data.get("session_id")
    if session_id in chat_sessions:
        del chat_sessions[session_id]
        return jsonify({"status": "deleted"})
    return jsonify({"error": "Session not found"}), 404



user_states = {}

# Weather function
def get_weather_response(user_message):
    """Fetch simple weather details using OpenWeatherMap API"""
    import re
    api_key = "5df620583c017e8fa8e2d918b1a4b370"

    # Try extracting city name dynamically
    match = re.search(r"weather in ([a-zA-Z\s]+)", user_message)
    city = match.group(1).strip().title() if match else "London"

    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
    data = requests.get(url).json()

    if data.get("cod") != 200:
        return f"❌ Sorry, I couldn't find the weather for '{city}'. Try another city!"

    desc = data["weather"][0]["description"].capitalize()
    temp = data["main"]["temp"]
    return f"🌤️ The weather in {city} is {desc} with {temp}°C right now!"


# EPL commentary function
genai.configure(api_key="AIzaSyB8tHO_IlfHvoG_gTFuThgqYL0rm-rmZ_A")

def get_epl_response(user_message):
    try:
        ai_model = genai.GenerativeModel("gemini-2.5-flash")
        prompt = f"Answer concisely and informatively: {user_message}"
        response = ai_model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"⚠️ Error: {e}"


@app.route("/chatbot", methods=["POST"])
def chatbot():
    try:
        user_id = "default_user"
        user_input = request.json.get("message", "").strip().lower()

        if user_id not in user_states:
            user_states[user_id] = {"step": 0, "data": {}, "mode": "predict"}

        state = user_states[user_id]
        steps = [
            "home_team", "away_team",
            "HS", "HST", "HC", "HY", "HR",
            "AS", "AST", "AC", "AY", "AR"
        ]

        # 🌍 Handle general (non-prediction) questions
        if state["step"] == 0:
            if any(word in user_input for word in ["weather", "temperature"]):
                reply = get_weather_response(user_input)
                return jsonify({"reply": reply})

            elif any(word in user_input for word in ["predict", "yes", "shall we predict"]):
                state["step"] = 1
                return jsonify({"reply": "👋 Great!😎 I’m your friendly neighborhood chatbot. I may not have WiFi emotions, but I’m always here to connect.\nWhich team is the **Home Team** today?"})

            elif any(word in user_input for word in ["top", "best", "performance", "team", "player"]):
                reply = get_epl_response(user_input)
                return jsonify({"reply": reply})

            elif any(word in user_input for word in ["time", "clock"]):
                now = datetime.datetime.now().strftime("%I:%M %p")
                reply = f"⏰ It's currently {now}. Perfect time for football predictions!"
                return jsonify({"reply": reply})

            elif any(word in user_input for word in ["hi", "hello", "hey"]):
                reply = "👋 Hey there! I’m your ScoreSight AI Assistant — ready to chat about football or predict a match?"
                return jsonify({"reply": reply})

            elif any(word in user_input for word in ["fact", "fun", "interesting"]):
                reply = "📚 Did you know? The fastest goal in football history was scored in just 2.4 seconds!"
                return jsonify({"reply": reply})

            elif any(word in user_input for word in ["match", "live", "doing"]):
                reply = "⚽ There are exciting matches happening — but let’s predict one together!"
                return jsonify({"reply": reply})
            else:
                try:
                    ai_model = genai.GenerativeModel("gemini-2.5-flash")
                    prompt = f"""
                    You are ScoreSight's friendly AI Assistant 🤖.
                    The user said: "{user_input}"
                    Respond conversationally, in a natural and fun way.
                    - If user asks for a joke → tell a short, funny football or general joke 😂.
                    - If user asks for motivation → give a short inspiring line 💪.
                    - If user asks for suggestions → give 2–3 creative suggestions 💡.
                    - If user asks something casual (like how are you, tell me something, etc.) → reply warmly like a friend.
                    - Keep replies short (2–4 lines max).
                    """
                    response = ai_model.generate_content(prompt)
                    reply = response.text
                except Exception as e:
                    reply = f"⚠️ Hmm, I had trouble thinking just now ({e}). Try again!"
                return jsonify({"reply": reply})

        # 🏁 Start the prediction flow if step > 0
        key = steps[state["step"] - 1]

        # Validate input
        if key in ["home_team", "away_team"]:
            invalid_terms = ["yes", "no", "ok", "hmm", "ready", "yep", "yeah", "sure", "okay"]
            if any(word in user_input for word in invalid_terms) or len(user_input) < 2:
                return jsonify({"reply": "❌ Please enter a valid team name, not a confirmation word."})
            state["data"][key] = user_input.title()
        else:
            try:
                state["data"][key] = float(user_input)
            except ValueError:
                return jsonify({"reply": f"❌ Please enter a numeric value for {key.upper()}."})

        # 🧭 Ask next question — conversational and natural tone
        if state["step"] < len(steps):
            next_key = steps[state["step"]]
            state["step"] += 1

            prev_key = key
            prev_val = state["data"].get(prev_key)
            home = state["data"].get("home_team", "")
            away = state["data"].get("away_team", "")

            # 🗣️ Friendly context-aware messages
            friendly_intro = ""
            if prev_key == "home_team":
                friendly_intro = f"Awesome! So {home} will defend their turf today 🏠. Let's see how they’ve been performing lately."
            elif prev_key == "away_team":
                friendly_intro = f"Nice matchup! {away} always bring their own flavor to the pitch 😎. Let’s talk about the numbers!"
            elif prev_key == "HS":
                if prev_val > 15:
                    friendly_intro = f"🔥 Whoa! {home} took {prev_val} shots — that’s serious attacking intent!"
                elif prev_val > 8:
                    friendly_intro = f"⚽ Solid! {home} had {prev_val} shots, showing steady offensive momentum."
                else:
                    friendly_intro = f"🧐 Only {prev_val} shots? Maybe they were more focused on holding possession."
            elif prev_key == "HST":
                if prev_val > 6:
                    friendly_intro = f"🎯 {home} was sharp today — {prev_val} shots actually hit the target!"
                elif prev_val > 3:
                    friendly_intro = f"👏 Not bad, {home} managed {prev_val} on target — some accuracy there!"
                else:
                    friendly_intro = f"😬 Only {prev_val} on target? They’ll want better finishing next time."
            elif prev_key == "HC":
                if prev_val > 8:
                    friendly_intro = f"🏟️ {home} piled on the pressure with {prev_val} corners — constant threat from set pieces!"
                elif prev_val > 4:
                    friendly_intro = f"⚡ A few corners ({prev_val}) show they kept the defense busy."
                else:
                    friendly_intro = f"🧱 Not many corners ({prev_val}). Maybe they struggled to break through."
            elif prev_key == "HY":
                if prev_val > 3:
                    friendly_intro = f"🟨 Discipline slipped a bit — {home} saw {prev_val} yellow cards flying around."
                elif prev_val > 0:
                    friendly_intro = f"⚖️ A couple of yellows ({prev_val}), not too bad but they’ll need control."
                else:
                    friendly_intro = f"💎 No yellow cards! Impressive discipline by {home}."
            elif prev_key == "HR":
                friendly_intro = f"🟥 Red card alert! That could’ve changed the whole game." if prev_val > 0 else "✅ No reds! Clean sheet in terms of discipline."
            elif prev_key == "AS":
                if prev_val > 12:
                    friendly_intro = f"🚀 {away} fired off {prev_val} shots — strong attacking presence on the road!"
                elif prev_val > 7:
                    friendly_intro = f"⚔️ {away} managed {prev_val} attempts — not bad for away play."
                else:
                    friendly_intro = f"😐 Only {prev_val} shots from {away}? Maybe they struggled to keep possession."
            elif prev_key == "AST":
                if prev_val > 6:
                    friendly_intro = f"🎯 {away} was laser-focused — {prev_val} on target!"
                elif prev_val > 3:
                    friendly_intro = f"🎯 {away} had a few decent chances ({prev_val} on target)."
                else:
                    friendly_intro = f"🥴 Just {prev_val} on target. They couldn’t test the keeper much."
            elif prev_key == "AC":
                if prev_val > 6:
                    friendly_intro = f"🏟️ The away team earned {prev_val} corners — they definitely kept attacking!"
                elif prev_val > 3:
                    friendly_intro = f"💨 {prev_val} corners — decent attacking opportunities."
                else:
                    friendly_intro = f"⚽ Not many corners ({prev_val}). The home defense did their job."
            elif prev_key == "AY":
                if prev_val > 3:
                    friendly_intro = f"🟨 {away} picked up {prev_val} yellows — things got heated!"
                elif prev_val > 0:
                    friendly_intro = f"⚖️ A couple of warnings for {away}, but nothing major."
                else:
                    friendly_intro = f"👏 {away} stayed cool — zero yellows!"
            elif prev_key == "AR":
                friendly_intro = f"🟥 {away} went down a player! That’s tough on the road." if prev_val > 0 else f"✅ All {away} players stayed on — good discipline."

            # Smooth transition messages
            next_prompt = {
                "away_team": f"{friendly_intro}\n\nWho is **{home}** playing against?",
                "HS": f"{friendly_intro}\n\nLet’s start simple — how many **Home Shots (HS)** did {home} take?",
                "HST": f"{friendly_intro}\n\nAnd out of those, how many **Shots on Target (HST)** for {home}?",
                "HC": f"{friendly_intro}\n\nNext up — any idea how many **Corners (HC)** they earned?",
                "HY": f"{friendly_intro}\n\nHow many **Yellow Cards (HY)** for {home}?",
                "HR": f"{friendly_intro}\n\nAnd how many **Red Cards (HR)** did they receive?",
                "AS": f"{friendly_intro}\n\nNow switching sides — how many **Shots (AS)** did {away} take?",
                "AST": f"{friendly_intro}\n\nAnd how many **Shots on Target (AST)** for {away}?",
                "AC": f"{friendly_intro}\n\nWhat about **Corners (AC)** for {away}?",
                "AY": f"{friendly_intro}\n\nAny **Yellow Cards (AY)** for {away}?",
                "AR": f"{friendly_intro}\n\nAny **Red Cards (AR)** for {away}?"
            }

            return jsonify({"reply": next_prompt[next_key]})

        # ✅ All inputs received → Make prediction
        if state["step"] >= len(steps):
            try:
                data = state["data"]
                home_team, away_team = data["home_team"], data["away_team"]

                # Encode teams
                if team_encoder:
                    home_encoded = safe_encode_team(home_team, team_encoder)
                    away_encoded = safe_encode_team(away_team, team_encoder)
                else:
                    home_encoded = label_encoders["HomeTeam"].transform([home_team])[0]
                    away_encoded = label_encoders["AwayTeam"].transform([away_team])[0]

                features = [[
                    home_encoded, away_encoded,
                    data["HS"], data["HST"], 0, data["HC"], data["HY"], data["HR"],
                    data["AS"], data["AST"], 0, data["AC"], data["AY"], data["AR"]
                ]]

                X_scaled = scaler.transform(features)
                prediction_encoded = model.predict(X_scaled)[0]
                prediction = target_encoder.inverse_transform([prediction_encoded])[0]

                # Probabilities
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(X_scaled)[0]
                    labels = list(target_encoder.classes_)
                    prob_dict = {labels[i]: round(proba[i] * 100, 2) for i in range(len(labels))}
                    home_pct = prob_dict.get('H', 0)
                    draw_pct = prob_dict.get('D', 0)
                    away_pct = prob_dict.get('A', 0)
                else:
                    home_pct, draw_pct, away_pct = 33.3, 33.3, 33.3

                # Result
                if prediction == "H":
                    result_text, winner = f"🏆 **{home_team} Wins!**", home_team
                elif prediction == "A":
                    result_text, winner = f"🏆 **{away_team} Wins!**", away_team
                else:
                    result_text, winner = "🤝 **Match Draw!**", "Draw"

                # 🥧 Pie Chart
                plt.figure(figsize=(4, 4))
                plt.pie([home_pct, draw_pct, away_pct],
                        labels=[home_team, "Draw", away_team],
                        autopct='%1.1f%%', startangle=90)
                plt.title("Winning Probabilities")
                buf = io.BytesIO()
                plt.savefig(buf, format='png', bbox_inches='tight', transparent=True)
                buf.seek(0)
                chart_base64 = base64.b64encode(buf.getvalue()).decode()
                plt.close()

                # 🎙️ Gemini Commentary
                commentary_prompt = (
                    f"Provide a short 2-line football-style commentary explaining why {winner} "
                    f"is predicted to win between {home_team} and {away_team}, based on stats like shots and discipline."
                )
                try:
                    gemini_model = genai.GenerativeModel("gemini-1.5-flash")
                    commentary = gemini_model.generate_content(commentary_prompt).text.strip()
                except Exception:
                    commentary = "⚽ Based on the stats, the predicted team showed stronger attacking and defensive consistency."

                # 🧾 Final Response
                reply = (
                    f"🏁 **{home_team} vs {away_team}**\n\n"
                    f"{result_text}\n\n"
                    f"📊 **Probabilities:**\n"
                    f"🏠 {home_team}: {home_pct}%\n"
                    f"🤝 Draw: {draw_pct}%\n"
                    f"🚀 {away_team}: {away_pct}%\n\n"
                    f"🎙️ *Gemini Commentary:* {commentary}\n\n"
                    f"💬 Thanks for using **ScoreSight AI Assistant!** ⚡"
                )

                # Reset state for next user
                user_states[user_id] = {"step": 0, "data": {}, "mode": "predict"}

                return jsonify({
                    "reply": reply,
                    "chart": f"data:image/png;base64,{chart_base64}"
                })

            except Exception as e:
                import traceback
                print("❌ Error:", e)
                traceback.print_exc()
                return jsonify({"reply": f"❌ Internal Error: {str(e)}"})

    except Exception as e:
        import traceback
        print("❌ Error:", e)
        traceback.print_exc()
        return jsonify({"reply": f"❌ Internal Error: {str(e)}"})


@app.route("/chat")
def chat():
    global user_states
    user_states["default_user"] = {"step": 0, "data": {}, "mode": "predict"}
    return render_template("chat.html")


#----------news updates------------
from flask import render_template, session, redirect, url_for
import feedparser
import requests
from bs4 import BeautifulSoup

# Make sure you have a default image in your static folder
DEFAULT_IMAGE = "/static/default-news.jpg"

def get_article_image(url):
    """Fetch the main image of a news article. Fallback to default."""
    try:
        r = requests.get(url, timeout=5)
        soup = BeautifulSoup(r.text, "html.parser")
        # BBC usually uses meta property="og:image"
        img_tag = soup.find("meta", property="og:image")
        if img_tag and img_tag.get("content"):
            return img_tag.get("content")
    except:
        pass
    return DEFAULT_IMAGE

@app.route("/news")
def latest_news():
    if 'user' not in session:
        return redirect(url_for('login_page'))

    try:
        # BBC Football RSS feed
        feed_url = "http://feeds.bbci.co.uk/sport/football/rss.xml"
        feed = feedparser.parse(feed_url)

        articles = []
        for entry in feed.entries[:8]:  # Top 8 articles
            img_url = get_article_image(entry.link)
            articles.append({
                "title": entry.title,
                "url": entry.link,
                "urlToImage": img_url,
                "timestamp": entry.published,
                "source": "BBC Sport"
            })

        if not articles:
            return render_template("news.html", error="⚠️ No news articles found.")

        return render_template("news.html", articles=articles)

    except Exception as e:
        return render_template("news.html", error=f"❌ Error fetching news: {str(e)}")


#----live matches----

@app.route("/live_matches")
def live_matches():
    if 'user' not in session:
        return redirect(url_for('login_page'))


    url = "https://v3.football.api-sports.io/fixtures?live=all"
    headers = {
        "X-RapidAPI-Key": os.getenv("API_FOOTBALL_KEY"),
        "X-RapidAPI-Host": "v3.football.api-sports.io"
    }

    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        data = response.json()

        matches = []
        for match in data.get("response", []):
            fixture = match["fixture"]
            teams = match["teams"]
            score = match["goals"]
            matches.append({
                "home_team": teams["home"]["name"],
                "away_team": teams["away"]["name"],
                "home_logo": teams["home"]["logo"],
                "away_logo": teams["away"]["logo"],
                "score_home": score["home"] if score["home"] is not None else 0,
                "score_away": score["away"] if score["away"] is not None else 0,
                "minute": fixture.get("status", {}).get("elapsed", "LIVE")
            })

        if not matches:
            return render_template("live_matches.html", error="⚠️ No live matches at the moment.")

        return render_template("live_matches.html", matches=matches)

    except Exception as e:
        return render_template("live_matches.html", error=f"❌ Error fetching live matches: {str(e)}")


#--------head to head compare--------
@app.route("/head_to_head", methods=["GET", "POST"])
def head_to_head():
    if 'user' not in session:
        return redirect(url_for('login_page'))

    # ✅ EPL team names with their API-Football IDs
    team_ids = {
        "Arsenal": 42,
        "Aston Villa": 66,
        "Bournemouth": 35,
        "Brentford": 55,
        "Brighton": 51,
        "Burnley": 44,
        "Chelsea": 49,
        "Crystal Palace": 52,
        "Everton": 45,
        "Fulham": 36,
        "Liverpool": 40,
        "Luton Town": 1359,
        "Manchester City": 50,
        "Manchester United": 33,
        "Newcastle United": 34,
        "Nottingham Forest": 65,
        "Sheffield United": 62,
        "Tottenham Hotspur": 47,
        "West Ham United": 48,
        "Wolverhampton Wanderers": 39,
    }

    teams = list(team_ids.keys())

    if request.method == "POST":
        team1 = request.form.get("team1")
        team2 = request.form.get("team2")

        if not team1 or not team2 or team1 == team2:
            return render_template("head_to_head.html", teams=teams, error="⚠️ Please select two different teams.")

        # ✅ Convert names to IDs
        id1 = team_ids.get(team1)
        id2 = team_ids.get(team2)

        if not id1 or not id2:
            return render_template("head_to_head.html", teams=teams, error="❌ Invalid team selection.")

        headers = {
            "X-RapidAPI-Key": os.getenv("API_FOOTBALL_KEY"),
            "X-RapidAPI-Host": "v3.football.api-sports.io"
        }

        url = f"https://v3.football.api-sports.io/fixtures/headtohead?h2h={id1}-{id2}"

        try:
            res = requests.get(url, headers=headers, timeout=10)
            data = res.json()
            matches = data.get("response", [])
            print("✅ H2H matches found:", len(matches))

            if not matches:
                return render_template("head_to_head.html", teams=teams, error="❌ No historical data found for these teams.")

            # --- Process data ---
            wins1 = wins2 = draws = 0
            recent_matches = matches[:5]

            for m in matches:
                score_home = m["goals"]["home"]
                score_away = m["goals"]["away"]
                home_team = m["teams"]["home"]["name"]
                away_team = m["teams"]["away"]["name"]

                if score_home == score_away:
                    draws += 1
                elif score_home > score_away:
                    if home_team == team1:
                        wins1 += 1
                    else:
                        wins2 += 1
                else:
                    if away_team == team1:
                        wins1 += 1
                    else:
                        wins2 += 1

            total = wins1 + wins2 + draws
            winrate1 = round((wins1 / total) * 100, 1)
            winrate2 = round((wins2 / total) * 100, 1)

            return render_template(
                "head_to_head.html",
                teams=teams,
                team1=team1,
                team2=team2,
                matches=recent_matches,
                wins_team1=wins1,
                wins_team2=wins2,
                draws=draws,
                team1_winrate=winrate1,
                team2_winrate=winrate2
            )

        except Exception as e:
            print("❌ Error fetching H2H:", e)
            return render_template("head_to_head.html", teams=teams, error=f"❌ Error: {str(e)}")

    # GET request
    return render_template("head_to_head.html", teams=teams)


#----main---------
if __name__ == "__main__":
    app.run(debug=True)