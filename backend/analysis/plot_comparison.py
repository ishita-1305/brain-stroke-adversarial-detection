import matplotlib.pyplot as plt

models = ["Baseline", "Adversarial"]
clean_acc = [1.0000, 0.9976]
adv_acc = [0.6122, 0.8253]

x = range(len(models))

plt.figure()
plt.bar(x, clean_acc, width=0.4, label="Clean", align='center')
plt.bar(x, adv_acc, width=0.4, label="Adversarial", align='edge')

plt.xticks(x, models)
plt.ylabel("Accuracy")
plt.title("Model Comparison under Clean vs Adversarial Conditions for densenet121")
plt.legend()

plt.savefig("model_comparison.png")
plt.show()