package ma.enset.nn.observer;

/** PATTERN OBSERVER : interface "Observer". Les composants dépendants du réseau l'implémentent. */
public interface NetworkObserver {
    void onStateChanged(String networkName, String oldState, String newState);
    default void onTrainingProgress(String networkName, int epoch, int totalEpochs, double loss) {}
    default void onPrediction(String networkName, double[] input, double[] output) {}
}
