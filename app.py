from flask import Flask, render_template, request, session, redirect, url_for
import bot
from sklearn.tree import _tree

app = Flask(__name__)
app.secret_key = 'replace-this-with-a-secret-key'

@app.route('/', methods=['GET', 'POST'])
def index():
    # list of all possible symptoms for the form
    symptoms = bot.cols
    result = None
    if request.method == 'POST':
        # form sends checkbox values under 'symptoms'
        selected = request.form.getlist('symptoms')
        result = bot.diagnose(selected)
    return render_template('index.html', symptoms=symptoms, result=result)

@app.route('/chat', methods=['GET', 'POST'])
def chat():
    # initialize session state if first visit
    if 'node' not in session:
        session['node'] = 0
        session['symptoms_present'] = []
        session['history'] = []
    tree = bot.clf.tree_
    feature_names = bot.cols
    question = None
    result = None

    if request.method == 'POST':
        ans = request.form.get('answer', '').lower()
        node = session.get('node', 0)
        # record the question and answer
        session['history'].append((feature_names[node], ans))
        if ans.startswith('y'):
            session['symptoms_present'].append(feature_names[node])
            next_node = tree.children_right[node]
        else:
            next_node = tree.children_left[node]
        # check if next_node is leaf
        if tree.feature[next_node] == _tree.TREE_UNDEFINED:
            # finished
            result = bot.diagnose(session['symptoms_present'])
            session['finished'] = True
        else:
            session['node'] = next_node
    # determine next question to ask if not finished
    if not session.get('finished'):
        node = session.get('node', 0)
        if tree.feature[node] != _tree.TREE_UNDEFINED:
            question = feature_names[node]
    return render_template('chat.html', history=session.get('history', []), question=question, result=result)

@app.route('/chat/reset')
def chat_reset():
    session.clear()
    return redirect(url_for('chat'))

@app.route('/describe', methods=['GET', 'POST'])
def describe_symptoms():
    """Allow users to describe symptoms in their own words and match to known symptoms"""
    symptoms = bot.cols
    matched = []
    user_input = None
    
    if request.method == 'POST':
        user_input = request.form.get('description', '').lower()
        if user_input:
            # Match user input keywords to symptom names
            matched = [sym for sym in symptoms if any(
                keyword in sym.lower() for keyword in user_input.split()
            )]
    
    return render_template('describe.html', symptoms=symptoms, matched=matched, user_input=user_input)

@app.route('/diagnose-from-describe', methods=['POST'])
def diagnose_from_describe():
    """Diagnose from user-selected symptoms from description"""
    selected = request.form.getlist('symptoms')
    result = bot.diagnose(selected)
    return render_template('result.html', result=result)

if __name__ == '__main__':
    # run the flask development server
    app.run(debug=True)
