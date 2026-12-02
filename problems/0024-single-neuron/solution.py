import math

def single_neuron_model(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> (list[float], float):

    probabilities = []
    for x in features:
        z = sum(xi * w for xi, w in zip(x, weights)) + bias
        p = 1 / (1 + math.exp(-z))
        probabilities.append(round(p, 4))
    
    mse = sum((p-t)**2 for p, t in zip(probabilities, labels)) / len(features)

    return probabilities, round(mse, 4)