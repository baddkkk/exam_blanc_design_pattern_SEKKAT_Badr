package ma.enset.nn.network;

import ma.enset.nn.layer.Layer;
import java.util.List;

/** PATTERN STRATEGY (amélioration) : algorithme d'apprentissage interchangeable. */
public interface TrainingStrategy {
    @FunctionalInterface interface ProgressListener { void onEpoch(int epoch, int total, double loss); }
    /** @return la perte finale */
    double train(List<Layer> layers, double[][] inputs, double[][] targets, int epochs, double lr, ProgressListener l);
}
