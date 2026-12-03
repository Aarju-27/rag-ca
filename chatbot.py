import re

from flask import Flask, jsonify, render_template_string, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

PORTAL = ("LPU Admit Portal", "https://admission.lpu.in/")
PROGRAMMES = (
    "LPU programme brochures and prospectus",
    "https://www.lpu.in/admission/prospectus-and-forms.php",
)
SCHOLARSHIPS = (
    "LPU scholarship categories",
    "https://www.lpu.in/scholarship/scholarship.php",
)

DATES = {
    "B.Tech": "https://www.lpu.in/nest/btech/important-dates.php",
    "MBA": "https://www.lpu.in/nest/MBA/important-dates.php",
    "Undergraduate": "https://www.lpu.in/nest/under-graduate/important-dates.php",
}

FEES = {
    "B.Tech": "https://www.lpu.in/nest/btech/fee-and-scholarship.php",
    "BCA (Data Science)": "https://www.lpu.in/programmes/bachelor-of-computer-application-bca-data-science",
    "MBA": "https://www.lpu.in/programmes/management/mba",
    "M.Sc. Data Science": "https://www.lpu.in/programmes/msc-data-science",
}

PROGRAMME_PATTERNS = {
    "B.Tech": r"\bb[\s.-]*tech\b",
    "BCA (Data Science)": r"\bbca\b",
    "MBA": r"\bmba\b",
    "M.Sc. Data Science": r"\bm[\s.-]*sc[.\s]*data science\b",
}

# Example questions used by TF-IDF to identify the student's topic.
examples = {
    "opening": [
        "when do admissions start",
        "when does admission open",
        "admission opening date",
        "when can i start applying",
    ],
    "deadline": [
        "what is the last date to apply",
        "where can i see my registration deadline",
        "admission deadline",
        "last date to register or book an exam slot",
    ],
    "courses": [
        "what courses are available",
        "list of programmes offered",
        "which degrees can i study at lpu",
    ],
    "fees": [
        "what is the course fee",
        "tuition fees for each semester",
        "how much does the programme cost",
    ],
    "scholarships": [
        "what scholarships are available",
        "can i get a scholarship based on my marks",
        "lpunest scholarship eligibility and financial aid",
    ],
}

training_questions = []
training_topics = []

for topic, questions in examples.items():
    training_questions.extend(questions)
    training_topics.extend([topic] * len(questions))

vectorizer = TfidfVectorizer(ngram_range=(1, 2))
training_vectors = vectorizer.fit_transform(training_questions)


def get_reply(question):
    # Find the closest example question.
    question_vector = vectorizer.transform([question])
    scores = cosine_similarity(question_vector, training_vectors)[0]
    best = scores.argmax()
    topic = training_topics[best] if scores[best] >= 0.28 else None

    # Pick out programme names so fee and date replies can link to the right page.
    text = question.lower()
    selected = [
        name for name, pattern in PROGRAMME_PATTERNS.items()
        if re.search(pattern, text)
    ]
    fee_links = [(f"{name} fees", FEES[name]) for name in selected or FEES]
    date_links = [(f"{name} important dates", DATES[name])
                  for name in selected if name in DATES]

    if "BCA (Data Science)" in selected:
        date_links.append(("Undergraduate important dates", DATES["Undergraduate"]))

    if not selected:
        date_links = [(f"{name} important dates", url) for name, url in DATES.items()]

    if topic == "opening":
        return (
            "Admission opening dates depend on your programme and intake. "
            "Open the LPU Admit Portal, select your programme, and check whether "
            "applications are open. For LPUNEST registration dates, use the schedule below.",
            [PORTAL, *date_links],
        )

    if topic == "deadline":
        return (
            "Sign in to the LPU Admit Portal and open your application to check "
            "the deadlines that apply to you. On the programme's schedule, "
            "check the last date to apply or book a test slot and the last date "
            "of admission separately.",
            [PORTAL, *date_links],
        )

    if topic == "courses":
        return (
            "LPU offers programmes in engineering, computer applications, "
            "management, sciences, commerce, design, law, and more. "
            "Examples include B.Tech, BCA, MBA, and M.Sc. Data Science.",
            [PROGRAMMES],
        )

    if topic == "fees":
        return (
            "Open the Fee or Fee & Scholarship section for your programme "
            "to see the published amount and the session it applies to. "
            "For BCA, the link below is for the Data Science specialization.",
            [*fee_links, PROGRAMMES] if not selected else fee_links,
        )

    if topic == "scholarships":
        return (
            "LPU lists scholarships based on qualifying marks, LPUNEST scores, "
            "national-level tests, sports, and other achievements. Check the "
            "eligibility criteria for your programme and admission session.",
            [SCHOLARSHIPS, *fee_links] if selected else [SCHOLARSHIPS],
        )

    return (
        "Try asking when admissions open, where to check your deadline, "
        "which courses are offered, or how fees and scholarships work.",
        [],
    )


PAGE = """
<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>LPU Admissions Chatbot</title>
    <style>
        * { box-sizing: border-box; }
        body {
            margin: 0;
            background: #f6f2ed;
            color: #29231f;
            font: 16px/1.55 system-ui, sans-serif;
        }
        main {
            width: min(800px, calc(100% - 24px));
            margin: clamp(12px, 5vw, 54px) auto;
            background: white;
            border-radius: 20px;
            overflow: hidden;
            box-shadow: 0 16px 48px #39221920;
        }
        header {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            padding: 18px 22px;
            background: #26201d;
            color: white;
            border-top: 5px solid #f38d42;
        }
        h1 { margin: 0; font-size: clamp(20px, 4vw, 28px); }
        button { cursor: pointer; font: inherit; border-radius: 10px; }
        #clear {
            background: transparent;
            color: white;
            border: 1px solid #9c8d86;
            padding: 6px 12px;
        }
        #messages {
            height: clamp(260px, 54vh, 520px);
            overflow-y: auto;
            padding: 20px;
            display: flex;
            flex-direction: column;
            gap: 12px;
            background: #fffcf8;
        }
        .message {
            align-self: flex-start;
            max-width: 90%;
            padding: 10px 14px;
            border-radius: 14px 14px 14px 4px;
            background: #faeadc;
            overflow-wrap: anywhere;
        }
        .user {
            align-self: flex-end;
            background: #994016;
            color: white;
            border-radius: 14px 14px 4px 14px;
        }
        .message strong { display: block; font-size: 13px; }
        .message ul { margin: 8px 0 0; padding-left: 20px; }
        a { color: #87380f; }
        form { display: flex; gap: 8px; padding: 14px 16px 4px; }
        input {
            flex: 1;
            min-width: 0;
            padding: 10px 12px;
            font: inherit;
            border: 1px solid #a8968a;
            border-radius: 10px;
        }
        #send { padding: 10px 16px; background: #994016; color: white; border: 0; }
        #send:hover { background: #773010; }
        #clear:hover { background: #493a33; }
        #status { margin: 0; min-height: 26px; padding: 0 16px 6px; font-size: 13px; }
        button:disabled { opacity: .65; cursor: wait; }
        :focus-visible { outline: 3px solid #d06429; outline-offset: 3px; }
    </style>
</head>
<body>
    <main>
        <header>
            <h1>LPU Admissions Chatbot</h1>
            <button id="clear" type="button">Clear chat</button>
        </header>

        <div id="messages" role="log" aria-label="Chat messages"></div>

        <form id="chat-form">
            <input id="question" aria-label="Your question"
                   placeholder="When do admissions start?"
                   maxlength="500" autocomplete="off" required>
            <button id="send" type="submit">Send</button>
        </form>
        <p id="status" role="status"></p>
    </main>

    <script>
        const messages = document.querySelector("#messages");
        const form = document.querySelector("#chat-form");
        const input = document.querySelector("#question");
        const feedback = document.querySelector("#status");
        const send = document.querySelector("#send");
        const clear = document.querySelector("#clear");

        function addMessage(speaker, text, links = []) {
            const bubble = document.createElement("div");
            bubble.className = speaker === "You" ? "message user" : "message";

            const label = document.createElement("strong");
            label.textContent = speaker;
            bubble.append(label, document.createTextNode(text));

            if (links.length) {
                const list = document.createElement("ul");
                for (const [name, url] of links) {
                    const item = document.createElement("li");
                    const link = document.createElement("a");
                    link.textContent = name;
                    link.href = url;
                    link.target = "_blank";
                    link.rel = "noopener noreferrer";
                    item.append(link);
                    list.append(item);
                }
                bubble.append(list);
            }

            messages.append(bubble);
            messages.scrollTop = messages.scrollHeight;
        }

        function resetChat() {
            messages.replaceChildren();
            input.value = "";
            feedback.textContent = "";
            addMessage(
                "LPU Admissions",
                "Hi! Ask me about admissions, registration deadlines, courses, fees, or scholarships."
            );
        }

        form.addEventListener("submit", async event => {
            event.preventDefault();
            const question = input.value.trim();
            if (!question || send.disabled) return;

            addMessage("You", question);
            input.value = "";
            input.disabled = send.disabled = clear.disabled = true;
            feedback.textContent = "Finding an answer…";

            try {
                const response = await fetch("/ask", {
                    method: "POST",
                    headers: {"Content-Type": "application/json"},
                    body: JSON.stringify({question})
                });

                if (!response.ok) throw new Error("Request failed");

                const data = await response.json();
                addMessage("LPU Admissions", data.answer, data.links);
                feedback.textContent = "";
            } catch {
                feedback.textContent = "Couldn't load a reply. Please try again.";
                input.value = question;
            } finally {
                input.disabled = send.disabled = clear.disabled = false;
                input.focus();
            }
        });

        clear.addEventListener("click", () => {
            resetChat();
            input.focus();
        });

        resetChat();
    </script>
</body>
</html>
"""


@app.get("/")
def home():
    return render_template_string(PAGE)


@app.post("/ask")
def ask():
    data = request.get_json(silent=True)
    question = data.get("question") if isinstance(data, dict) else None

    if not isinstance(question, str) or not 1 <= len(question.strip()) <= 500:
        return jsonify(error="Enter a question between 1 and 500 characters."), 400

    answer, links = get_reply(question.strip())
    return jsonify(answer=answer, links=links)


if __name__ == "__main__":
    app.run(port=5002)