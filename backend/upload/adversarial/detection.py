def detect_adversarial(original_conf, adv_conf, threshold=0.1):
    change = abs(original_conf - adv_conf)

    return {
        "is_adversarial": change > threshold,
        "confidence_drop": float(change)
    }
