package ma.enset.nn.network;

/** État final : le réseau est entraîné (ou ajusté par fit) et peut prédire. */
final class TrainedState implements NetworkState {
    static final TrainedState INSTANCE = new TrainedState();
    private TrainedState() {}
    public String name() { return "Trained"; }
    public void fit(NeuralNetwork nn) { throw new IllegalStateException("fit() impossible : le réseau est déjà prêt (Trained)"); }
    /** Ré-entraînement autorisé : Trained -> Training -> Trained. */
    public void train(NeuralNetwork nn, double[][] x, double[][] y, int epochs, double lr) {
        nn.executeTraining(x, y, epochs, lr, this);
    }
    public double[] predict(NeuralNetwork nn, double[] input) {
        double[] out = nn.forwardPass(input);
        nn.firePrediction(input, out);
        return out;
    }
}
