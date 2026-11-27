package ma.enset.nn.network;

/** État initial : le réseau est en cours de construction. */
final class ConstructionState implements NetworkState {
    static final ConstructionState INSTANCE = new ConstructionState();
    private ConstructionState() {}
    public String name() { return "Construction"; }

    /** fit : valide la topologie puis rend le réseau exécutable (état Trained = prêt à prédire). */
    public void fit(NeuralNetwork nn) {
        nn.validateTopology();
        nn.setState(TrainedState.INSTANCE);
    }
    public void train(NeuralNetwork nn, double[][] x, double[][] y, int epochs, double lr) {
        nn.executeTraining(x, y, epochs, lr, this);
    }
    public double[] predict(NeuralNetwork nn, double[] input) {
        throw new IllegalStateException("predict() impossible : le réseau est en état Construction (appeler fit() ou train())");
    }
}
