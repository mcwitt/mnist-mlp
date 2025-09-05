# %%
# %config InlineBackend.figure_format = "retina"

# %%
# pyright: reportUnusedCallResult=false
# pyright: reportUnusedExpression=false

# %%
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import ConfusionMatrixDisplay

# %%
from torchvision import datasets


def get_mnist(train: bool):
    dataset = datasets.MNIST("./data", train=train, download=True)
    x = dataset.data.numpy()
    n, w, h = x.shape
    x = x.reshape(n, w * h)
    x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
    y = dataset.targets.numpy()
    return x, y, dataset.classes


x_train, y_train, classes = get_mnist(train=True)

num_classes = len(classes)


# %%
def show_example(x, y, classes, i=None):
    if i is None:
        i = np.random.default_rng().choice(len(x))
    image, label = x[i], y[i]
    plt.imshow(image.reshape((28, 28)), cmap="gray")
    plt.title(f"Label: {classes[label]}")
    plt.axis("off")


# %%
n = 5
_, axs = plt.subplots(n, n)

with plt.style.context({"axes.titlesize": 8}):
    for ax in axs.flat:
        plt.sca(ax)
        show_example(x_train, y_train, classes)
    plt.subplots_adjust(hspace=0.5)


# %%
def g(z):
    return 1.0 / (1.0 + np.exp(-z))


# %%
z_ = np.linspace(-5, 5)
a_ = g(z_)
plt.plot(z_, a_)


# %%
def forward(x, params):
    tape = []

    # `a` refers to activations in previous layer
    # `z` refers to logits in current layer

    # first layer; don't apply activation function to input
    a = x
    W, b = params[0]
    z = a @ W + b
    tape.append((a, z))

    for W, b in params[1:]:
        a = g(z)
        z = a @ W + b
        tape.append((a, z))

    return z, tape


# %%
rng = np.random.default_rng(1337)

d_in = 784
d_out = 10


def init_weights(shape, rng):
    d_in, d_out = shape
    scale = np.sqrt(6.0 / (d_in + d_out))
    return rng.uniform(-scale, scale, shape)


def init_linear(d_in, d_out, rng):
    return (
        init_weights((d_in, d_out), rng),
        np.zeros((1, d_out)),
    )


params = [
    init_linear(d_in, 32, rng),
    init_linear(32, 32, rng),
    init_linear(32, d_out, rng),
]

# %%
x_, y_ = x_train[:20], y_train[:20]
logits_, _ = forward(x_, params)
logits_.shape


# %%
def loss(logits, labels):
    log_probs = logits - logsumexp(logits, -1, keepdims=True)
    return -np.mean(log_probs[np.arange(len(log_probs)), labels])


# %%
logits_, _ = forward(x_, params)

# %%
loss(logits_, y_)


# %%
def onehot(labels, nc):
    n = len(labels)
    r = np.zeros((n, nc))
    r[np.arange(n), labels] = 1.0
    return r


def grad_loss(logits, labels):
    log_probs = logits - logsumexp(logits, -1, keepdims=True)
    probs = np.exp(log_probs)
    ys = onehot(labels, num_classes)
    return probs - ys


def grad_g(z):
    a = g(z)
    return a * (1 - a)


def backward(d_logits, params, tape):
    grads = []

    layers_rev = reversed(list(zip(params, tape)))

    # last layer; d_z = d_logits
    (W, _), (a, z) = next(layers_rev)
    d_z = d_logits
    d_W = a.T @ d_z
    d_b = d_z.sum(0, keepdims=True)
    grads.append((d_W, d_b))

    d_a = d_z @ W.T

    for (W, _), (a, z) in layers_rev:
        d_z = d_a * grad_g(z)
        d_W = a.T @ d_z
        d_b = d_z.sum(0, keepdims=True)
        grads.append((d_W, d_b))

        d_a = d_z @ W.T

    grads = grads[::-1]

    return grads


# %%
params = [
    init_linear(d_in, 64, rng),
    init_linear(64, 64, rng),
    init_linear(64, d_out, rng),
]

# %%
logits, tape = forward(x_train, params)
loss(logits, y_train)

# %%
x_test, y_test, _ = get_mnist(train=False)


# %%
def batches(xs, batch_size):
    for idx in range(0, len(xs), batch_size):
        yield xs[idx : idx + batch_size]


# %%
lr = 0.003
batch_size = 100
print_interval = 5

for epoch in range(50):
    if epoch % print_interval == 0:
        logits_train, _ = forward(x_train, params)
        logits_test, _ = forward(x_test, params)
        print(
            f"before epoch {epoch:3d};",
            f"train loss {loss(logits_train, y_train):.3f};",
            f"test loss {loss(logits_test, y_test):.3f}",
        )

    for x_b, y_b in zip(batches(x_train, batch_size), batches(y_train, batch_size)):
        logits, tape = forward(x_b, params)
        d_logits = grad_loss(logits, y_b)
        grads = backward(d_logits, params, tape)

        for (W, b), (dW, db) in zip(params, grads):
            W -= lr * dW / batch_size
            b -= lr * db / batch_size


# %%
logits_, _ = forward(x_test, params)

# %%
preds = np.argmax(logits_, axis=1)
preds

# %%
ConfusionMatrixDisplay.from_predictions(y_test, preds)

# %%
W, _ = params[0]
_, axs = plt.subplots(8, 8)
for w, ax in zip(W.T, axs.flat):
    ax.imshow(w.reshape((28, 28)))
    ax.axis("off")

# %% [markdown]
#
# # fashion-mnist


# %%
def get_fashion_mnist(train: bool):
    dataset = datasets.FashionMNIST("./data", train=train, download=True)
    x = dataset.data.numpy()
    n, w, h = x.shape
    x = x.reshape(n, w * h)
    x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
    y = dataset.targets.numpy()
    return x, y, dataset.classes


x_train, y_train, classes = get_fashion_mnist(train=True)
x_test, y_test, _ = get_fashion_mnist(train=False)

# %%
n = 5
_, axs = plt.subplots(n, n)

with plt.style.context({"axes.titlesize": 8}):
    for ax in axs.flat:
        plt.sca(ax)
        show_example(x_train, y_train, classes)
    plt.subplots_adjust(hspace=0.5)

# %%
params = [
    init_linear(d_in, 64, rng),
    init_linear(64, 64, rng),
    init_linear(64, d_out, rng),
]

# %%
lr = 0.003
batch_size = 100
print_interval = 5

for epoch in range(50):
    if epoch % print_interval == 0:
        logits_train, _ = forward(x_train, params)
        logits_test, _ = forward(x_test, params)
        print(
            f"before epoch {epoch:3d};",
            f"train loss {loss(logits_train, y_train):.3f};",
            f"test loss {loss(logits_test, y_test):.3f}",
        )

    for x_b, y_b in zip(batches(x_train, batch_size), batches(y_train, batch_size)):
        logits, tape = forward(x_b, params)
        d_logits = grad_loss(logits, y_b)
        grads = backward(d_logits, params, tape)

        for (W, b), (dW, db) in zip(params, grads):
            W -= lr * dW / batch_size
            b -= lr * db / batch_size

# %%
logits_, _ = forward(x_test, params)

# %%
preds = np.argmax(logits_, axis=1)
ConfusionMatrixDisplay.from_predictions(y_test, preds)

# %%
W, _ = params[0]
_, axs = plt.subplots(8, 8)
for w, ax in zip(W.T, axs.flat):
    ax.imshow(w.reshape((28, 28)))
    ax.axis("off")

# %%
