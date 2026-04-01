import matplotlib.pyplot as plt

models = ["Baseline", "Adversarial"]
clean_acc = [0.9984, 0.9844]
adv_acc = [0.6453, 0.7273]

x = range(len(models))

plt.figure()
plt.bar(x, clean_acc, width=0.4, label="Clean", align='center')
plt.bar(x, adv_acc, width=0.4, label="Adversarial", align='edge')

plt.xticks(x, models)
plt.ylabel("Accuracy")
plt.title("Model Comparison under Clean vs Adversarial Conditions")
plt.legend()

plt.savefig("model_comparison.png")
plt.show()