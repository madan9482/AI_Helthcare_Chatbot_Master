import pandas as pd
from sklearn import preprocessing
from sklearn.tree import DecisionTreeClassifier,_tree
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn import model_selection
from sklearn.tree import export_graphviz
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)


# load data and train classifier once at import so other modules can use it
training = pd.read_csv('Training.csv')
testing  = pd.read_csv('Testing.csv')
cols     = list(training.columns[:-1])  # symptom feature names

x        = training[cols]
y        = training['prognosis']

reduced_data = training.groupby(training['prognosis']).max()

# mapping strings to numbers for prognosis labels
le = preprocessing.LabelEncoder()
le.fit(y)
y_encoded = le.transform(y)

# split and train
x_train, x_test, y_train, y_test = train_test_split(x, y_encoded, test_size=0.33, random_state=42)

clf1  = DecisionTreeClassifier()
clf = clf1.fit(x_train,y_train)

# model utilities
importances = clf.feature_importances_
indices = np.argsort(importances)[::-1]
features = cols

#feature_importances
#for f in range(10):
#    print("%d. feature %d - %s (%f)" % (f + 1, indices[f], features[indices[f]] ,importances[indices[f]]))

# basic precautions dictionary used for both CLI and web mode
precautions_dict = {
    'Fungal infection': [
        'Keep the affected area clean and dry',
        'Avoid sharing personal items like towels or clothing',
        'Use prescribed antifungal medication as directed'
    ],
    'Allergy': [
        'Identify and avoid known allergens',
        'Take antihistamines if recommended by a doctor',
        'Keep living areas free of dust and pet dander'
    ],
    'GERD': [
        'Avoid spicy or acidic foods',
        'Eat smaller meals and do not lie down immediately after eating',
        'Maintain a healthy weight and consult a doctor for medication'
    ],
    # additional entries can be added as needed
}

def get_precautions(disease_name):
    """Return a list of precautions for a given disease. Provide a generic fallback."""
    return precautions_dict.get(disease_name, [
        'Consult a healthcare professional for proper guidance',
        'Maintain good hygiene and stay hydrated',
        'Follow any instructions given by your physician'
    ])

def print_disease(node):
    node = node[0]
    val  = node.nonzero()
    disease = le.inverse_transform(val[0])
    return disease

# new helper: predict based on explicit symptom list

def diagnose(symptoms_present):
    """Given an iterable of symptom names return prediction details."""
    # build input vector
    row = {sym: (1 if sym in symptoms_present else 0) for sym in cols}
    input_df = pd.DataFrame([row])
    pred_code = clf.predict(input_df)[0]
    disease = le.inverse_transform([pred_code])[0]
    # calculate symptoms_given and confidence
    red_cols = reduced_data.columns
    # reduced_data.loc[disease] may return a Series; ensure numpy array
    row_vals = np.atleast_1d(reduced_data.loc[disease].values)
    idxs = row_vals.nonzero()[0]
    symptoms_given = red_cols[idxs]
    confidence = len(set(symptoms_present) & set(symptoms_given)) / float(len(symptoms_given)) if len(symptoms_given) > 0 else 0.0
    return {
        'disease': disease,
        'symptoms_present': symptoms_present,
        'symptoms_given': list(symptoms_given),
        'confidence': confidence,
        'precautions': get_precautions(disease)
    }

# interactive CLI logic wrapped for use when run as script

def interactive():
    print("Please reply Yes or No for the following symptoms")
    def tree_to_code(tree, feature_names):
        tree_ = tree.tree_
        feature_name = [
            feature_names[i] if i != _tree.TREE_UNDEFINED else "undefined!"
            for i in tree_.feature
        ]
        symptoms_present = []
        def recurse(node, depth):
            indent = "  " * depth
            if tree_.feature[node] != _tree.TREE_UNDEFINED:
                name = feature_name[node]
                print(name + " ?")
                ans = input().lower()
                val = 1 if ans == 'yes' else 0
                if  val <= tree_.threshold[node]:
                    recurse(tree_.children_left[node], depth + 1)
                else:
                    symptoms_present.append(name)
                    recurse(tree_.children_right[node], depth + 1)
            else:
                present_disease = print_disease(tree_.value[node])
                print("You may have " + present_disease)
                red_cols = reduced_data.columns 
                symptoms_given = red_cols[reduced_data.loc[present_disease].values[0].nonzero()]
                print("symptoms present  " + str(list(symptoms_present)))
                print("symptoms given "  +  str(list(symptoms_given)) )  
                confidence_level = (1.0*len(symptoms_present))/len(symptoms_given)
                print("confidence level is " + str(confidence_level))
                for dis in (present_disease if hasattr(present_disease, '__iter__') else [present_disease]):
                    print("\nPrecautions for " + dis + ":")
                    for p in get_precautions(dis):
                        print(" - " + p)
        recurse(0, 1)
    tree_to_code(clf, cols)
def tree_to_code(tree, feature_names):
    tree_ = tree.tree_
    #print(tree_)
    feature_name = [
        feature_names[i] if i != _tree.TREE_UNDEFINED else "undefined!"
        for i in tree_.feature
    ]
    #print("def tree({}):".format(", ".join(feature_names)))
    symptoms_present = []
    def recurse(node, depth):
        indent = "  " * depth
        if tree_.feature[node] != _tree.TREE_UNDEFINED:
            name = feature_name[node]
            threshold = tree_.threshold[node]
            print(name + " ?")
            ans = input()
            ans = ans.lower()
            if ans == 'yes':
                val = 1
            else:
                val = 0
            if  val <= threshold:
                recurse(tree_.children_left[node], depth + 1)
            else:
                symptoms_present.append(name)
                recurse(tree_.children_right[node], depth + 1)
        else:
            present_disease = print_disease(tree_.value[node])
            print( "You may have " +  present_disease )
            red_cols = reduced_data.columns 
            symptoms_given = red_cols[reduced_data.loc[present_disease].values[0].nonzero()]
            print("symptoms present  " + str(list(symptoms_present)))
            print("symptoms given "  +  str(list(symptoms_given)) )  
            confidence_level = (1.0*len(symptoms_present))/len(symptoms_given)
            print("confidence level is " + str(confidence_level))
            # print precaution suggestions
            # present_disease may be array-like; iterate
            for dis in (present_disease if hasattr(present_disease, '__iter__') else [present_disease]):
                print("\nPrecautions for " + dis + ":")
                for p in get_precautions(dis):
                    print(" - " + p)

    recurse(0, 1)

# default behaviour when executed directly
if __name__ == "__main__":
    interactive()

