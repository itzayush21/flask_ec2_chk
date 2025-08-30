from flask import Flask, request, jsonify, render_template_string
import google.generativeai as genai
import os, json
from diet_planner import generate_diet_plan_from_prompt
import markdown
import re
from dotenv import load_dotenv
load_dotenv()

app = Flask(__name__)

# ✅ Use correct env var (don’t paste raw API key in code!)
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

def clean_markdown(text):
    # Remove **bold**
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    # Remove ## headings
    text = re.sub(r"##\s*", "", text)
    # Remove # headings
    text = re.sub(r"#\s*", "", text)
    return text


@app.route("/generate", methods=["POST","GET"])
def generate():
    try:
        data = request.json
        user_input = data.get("prompt", "")

        if not user_input.strip():
            return jsonify({"error": "Prompt is required"}), 400

        prompt = f"""
        You are a professional chef. Based on the given input, generate a complete recipe.
        - If the input is a list of ingredients, suggest the best dish that can be prepared and give the recipe.
        - If the input is a dish name, directly provide the recipe.
        - Always return the response as plain text.
        - SUB HEADERS: Ingredients, Instructions, and optionally Nutrition.
        - Use bullet points for Ingredients and numbered steps for Instructions.
        Input: {user_input}
        """

        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(prompt)

        # Try parsing Gemini's output as JSON
        try:
            recipe = json.loads(response.text)
            return jsonify(recipe)
        except Exception:
            return jsonify({"raw_response": response.text}), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500
    

@app.route("/ask", methods=["POST","GET"])
def ask_question():
    try:
        data = request.json
        user_input = data.get("prompt", "")
        
        if not user_input.strip():
            return jsonify({"error": "Dish name or question is required"}), 400

        prompt = f"""
        You are a professional chef. The user is currently cooking a dish mentioned in user input.
        Answer the following question in a helpful and concise way:
        User_input: {user_input}
        Always return the response as plain text.
        """

        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(prompt)
        print(response.text)
        # Extract text
        content_text = response.text
        cleaned_text = clean_markdown(content_text)

        return jsonify({"response": cleaned_text})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/diet", methods=["POST","GET"])
def generate_diet():
    try:
        data = request.json
        user_input = data.get("prompt", "")

        if not user_input.strip():
            return jsonify({"error": "Prompt is required"}), 400

        diet_plan = clean_markdown(generate_diet_plan_from_prompt(user_input))
        
        return jsonify({"diet_response": diet_plan})

    except Exception as e:
        return jsonify({"error": str(e)}), 500
    
    


if __name__ == "__main__":
    app.run(port=5000, debug=True)
