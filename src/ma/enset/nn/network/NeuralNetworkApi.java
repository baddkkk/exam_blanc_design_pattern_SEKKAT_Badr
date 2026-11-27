package ma.enset.nn.network;

import ma.enset.nn.layer.Layer;
import ma.enset.nn.observer.NetworkObserver;
import ma.enset.nn.security.Secured;
import java.util.List;
import java.util.function.UnaryOperator;

/**
 * Contrat public du réseau. C'est l'interface proxifiée par les aspects (journalisation, sécurité) ;
 * les règles d'accès sont déclarées avec @Secured.
 */
public interface NeuralNetworkApi {
    @Secured(roles = {"ADMIN", "DATA_SCIENTIST"})
    void fit();

    @Secured(roles = {"ADMIN", "DATA_SCIENTIST"})
    void train(double[][] inputs, double[][] targets, int epochs, double learningRate);

    @Secured(roles = {"ADMIN", "DATA_SCIENTIST", "USER"})
    double[] predict(double[] input);

    @Secured(roles = {"ADMIN", "DATA_SCIENTIST"})
    void decorateLayer(int layerIndex, UnaryOperator<Layer> decorator);

    String getName();
    String getStateName();
    List<Layer> getLayers();
    void addObserver(NetworkObserver observer);
    void removeObserver(NetworkObserver observer);
}
