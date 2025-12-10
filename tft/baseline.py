import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from tqdm.notebook import tqdm


def main():
    input_file_path = 'data/challenger_match_infos.json'

    with open(input_file_path, 'r') as json_file:
        challenger_match_infos = json.load(json_file)

    matches = []
    for match in challenger_match_infos:
        if 'info' in match and 'participants' in match['info']:
            for participant in match['info']['participants']:
                data = {
                    'placement': participant['placement'],
                    'level': participant['level'],
                    'gold_left': participant['gold_left'],
                    'players_eliminated': participant['players_eliminated'],
                    'total_damage_to_players': participant['total_damage_to_players'],
                    'augments': '|'.join(participant['augments']),
                    'traits': '|'.join([trait['name'] for trait in participant['traits']])
                }
                matches.append(data)

    df = pd.DataFrame(matches)

    df['win'] = df['placement'] <= 4
    df = df.drop(columns=['placement'])

    df = pd.get_dummies(df, columns=['augments', 'traits'], drop_first=True)

    X = df.drop(columns=['win'])
    y = df['win']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = SGDClassifier(max_iter=1, tol=None, warm_start=True)
    epochs = 500
    for epoch in tqdm(range(epochs), desc="Training Progress"):
        model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    # print(f'Accuracy: {accuracy}')
    # print(confusion_matrix(y_test, y_pred))
    # print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    main()
