package ma.enset.nn.network;

import ma.enset.nn.layer.Layer;
import ma.enset.nn.layer.LayerType;
import ma.enset.nn.observer.NetworkObserver;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.function.UnaryOperator;

/**
 * Réseau de neurones : agrégat de couches, contexte du PATTERN STATE et sujet (Subject) du
 * PATTERN OBSERVER. Les méthodes à visibilité package sont réservées aux états.
 */
public class NeuralNetwork implements NeuralNetworkApi {
    private final String name;
    private final List<Layer> coreLayers;                 // couches + décorateurs (sans proxys AOP)
    private List<Layer> pipeline;                         // couches exposées (éventuellement proxifiées)
    private UnaryOperator<Layer> enhancer = UnaryOperator.identity();   // fournit les aspects aux couches
    private final TrainingStrategy strategy;
    private final List<NetworkObserver> observers = new ArrayList<>();
    private NetworkState state = ConstructionState.INSTANCE;

    NeuralNetwork(String name, List<Layer> layers, TrainingStrategy strategy) {
        this.name = name; this.coreLayers = new ArrayList<>(layers); this.strategy = strategy;
        rebuildPipeline();
    }

    // ------------------------- API publique (déléguée à l'état) -------------------------
    @Override public void fit() { state.fit(this); }
    @Override public void train(double[][] x, double[][] y, int epochs, double lr) { state.train(this, x, y, epochs, lr); }
    @Override public double[] predict(double[] input) { return state.predict(this, input); }

    @Override
    public void decorateLayer(int idx, UnaryOperator<Layer> decorator) {
        if (idx < 0 || idx >= coreLayers.size()) throw new IndexOutOfBoundsException("couche " + idx);
        coreLayers.set(idx, decorator.apply(coreLayers.get(idx)));       // PATTERN DECORATOR : ajout dynamique
        rebuildPipeline();
    }
    @Override public String getName() { return name; }
    @Override public String getStateName() { return state.name(); }
    @Override public List<Layer> getLayers() { return Collections.unmodifiableList(pipeline); }
    @Override public void addObserver(NetworkObserver o) { observers.add(o); }
    @Override public void removeObserver(NetworkObserver o) { observers.remove(o); }

    // ------------------------- réservé aux états / au builder -------------------------
    void setLayerEnhancer(UnaryOperator<Layer> e) { this.enhancer = e; rebuildPipeline(); }

    private void rebuildPipeline() {
        List<Layer> p = new ArrayList<>();
        for (Layer l : coreLayers) p.add(enhancer.apply(l));
        this.pipeline = p;
    }

    void setState(NetworkState newState) {
        String old = state.name();
        this.state = newState;
        for (NetworkObserver o : new ArrayList<>(observers)) o.onStateChanged(name, old, newState.name());   // notification
    }

    double[] forwardPass(double[] input) {
        double[] x = input;
        for (Layer l : pipeline) x = l.forward(x);
        return x;
    }

    void firePrediction(double[] in, double[] out) {
        for (NetworkObserver o : new ArrayList<>(observers)) o.onPrediction(name, in, out);
    }

    void validateTopology() {
        if (coreLayers.size() < 2) throw new IllegalStateException("Au moins une couche d'entrée et une de sortie");
        if (coreLayers.get(0).getType() != LayerType.INPUT) throw new IllegalStateException("La première couche doit être INPUT");
        if (coreLayers.get(coreLayers.size() - 1).getType() != LayerType.OUTPUT) throw new IllegalStateException("La dernière couche doit être OUTPUT");
        for (int l = 1; l < coreLayers.size(); l++) {
            int prevSize = coreLayers.get(l - 1).size();
            for (var n : coreLayers.get(l).getNeurons())
                if (n.getIncoming().size() != prevSize)
                    throw new IllegalStateException("Couche " + l + " : le neurone " + n.getId() + " n'est pas entièrement connecté");
        }
    }

    /** Transition Training puis Trained (ou retour à l'état de départ si l'entraînement échoue). */
    void executeTraining(double[][] x, double[][] y, int epochs, double lr, NetworkState fallback) {
        if (x.length == 0 || x.length != y.length) throw new IllegalArgumentException("jeu de données vide ou incohérent");
        if (x[0].length != coreLayers.get(0).size() || y[0].length != coreLayers.get(coreLayers.size() - 1).size())
            throw new IllegalArgumentException("dimensions incompatibles avec la topologie du réseau");
        validateTopology();
        setState(TrainingState.INSTANCE);
        try {
            int step = Math.max(1, epochs / 10);
            strategy.train(coreLayers, x, y, epochs, lr, (e, total, loss) -> {
                if (e % step == 0 || e == epochs)
                    for (NetworkObserver o : new ArrayList<>(observers)) o.onTrainingProgress(name, e, total, loss);
            });
            setState(TrainedState.INSTANCE);
        } catch (RuntimeException ex) {
            setState(fallback);
            throw ex;
        }
    }
}
