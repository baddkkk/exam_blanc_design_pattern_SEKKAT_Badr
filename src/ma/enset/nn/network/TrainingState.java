package ma.enset.nn.network;

/** État transitoire pendant l'entraînement : aucune opération publique n'est autorisée. */
final class TrainingState implements NetworkState {
    static final TrainingState INSTANCE = new TrainingState();
    private TrainingState() {}
    public String name() { return "Training"; }
    public void fit(NeuralNetwork nn) { throw new IllegalStateException("fit() impossible : entraînement en cours"); }
    public void train(NeuralNetwork nn, double[][] x, double[][] y, int e, double lr) {
        throw new IllegalStateException("train() impossible : entraînement déjà en cours");
    }
    public double[] predict(NeuralNetwork nn, double[] input) {
        throw new IllegalStateException("predict() impossible : le réseau est en cours d'entraînement");
    }
}
