package ma.enset.nn.layer;

import ma.enset.nn.core.Neuron;
import java.util.List;

/**
 * Composant commun des couches ET de leurs décorateurs (PATTERN DECORATOR : rôle "Component").
 * Interface volontairement définie pour pouvoir aussi être proxifiée par les aspects (AOP).
 */
public interface Layer {
    double[] forward(double[] input);
    List<Neuron> getNeurons();
    LayerType getType();
    String getName();
    /** Retourne la couche "noyau" (sans décorateurs) : utilisée par l'apprentissage. */
    Layer unwrap();
    double[] getLastInput();
    double[] getLastSums();
    double[] getLastOutput();
    default int size() { return getNeurons().size(); }
}
