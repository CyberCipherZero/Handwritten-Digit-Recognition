import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import optuna
import mlflow
import mlflow.pytorch
from dataset import load_data
from model import build_model, accuracy

torch.set_num_threads(1)
X_train, X_val, X_test, y_train, y_val, y_test = load_data()


def train(hidden_size, learning_rate, X, y):
    torch.manual_seed(42)
    model = build_model(hidden_size)
    loader = DataLoader(TensorDataset(X, y), batch_size=64, shuffle=True)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for epoch in range(10):
        model.train()
        total_loss = 0
        for inputs, labels in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(inputs), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
        mlflow.log_metric('training_loss', total_loss / len(y), step=epoch + 1)
    return model


def objective(trial):
    hidden_size = trial.suggest_categorical('hidden_size', [16, 32, 64])
    learning_rate = trial.suggest_categorical('learning_rate', [0.001, 0.005, 0.01])
    with mlflow.start_run(run_name=f'Trial {trial.number + 1}'):
        mlflow.log_params(trial.params)
        mlflow.log_params({'epochs': 10, 'batch_size': 64})
        model = train(hidden_size, learning_rate, X_train, y_train)
        score = accuracy(model, X_val, y_val)
        mlflow.log_metric('validation_accuracy', score)
    return score


mlflow.set_tracking_uri('sqlite:///mlflow.db')
mlflow.set_experiment('Handwritten Digit Recognition')
study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=5)

with mlflow.start_run(run_name='Final Model'):
    mlflow.log_params(study.best_params)
    mlflow.log_params({'epochs': 10, 'batch_size': 64})
    mlflow.log_metric('best_validation_accuracy', study.best_value)
    model = train(**study.best_params, X=torch.cat((X_train, X_val)), y=torch.cat((y_train, y_val)))
    score = accuracy(model, X_test, y_test)
    mlflow.log_metric('test_accuracy', score)
    mlflow.pytorch.log_model(model, name='model', serialization_format='pickle')
    torch.save({'hidden_size': study.best_params['hidden_size'],
                'weights': model.state_dict(), 'test_accuracy': score}, 'model.pth')
    mlflow.log_artifact('model.pth')
    print('Best parameters:', study.best_params)
    print(f'Test accuracy: {score:.2%}')
