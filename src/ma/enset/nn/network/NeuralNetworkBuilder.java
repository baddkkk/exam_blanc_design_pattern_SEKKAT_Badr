package ma.enset.nn.network;

import ma.enset.nn.activation.ActivationFactory;
import ma.enset.nn.activation.ActivationFunction;
import ma.enset.nn.aop.Aspect;
import ma.enset.nn.aop.AopProxy;
import ma.enset.nn.core.Connection;
import ma.enset.nn.core.Neuron;
import ma.enset.nn.layer.Layer;
import ma.enset.nn.layer.LayerFactory;
import ma.enset.nn.layer.LayerType;
import ma.enset.nn.observer.NetworkObserver;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.function.UnaryOperator;

/**
 * PATTERN BUILDER : construction pas à pas d'un réseau entièrement connecté (poids initiaux dans [0,1]),
 * avec décorateurs de couches, observateurs et aspects optionnels.
 */
public class NeuralNetworkBuilder {
    private static final class Spec {
        final LayerType type; final int size; final String activation;
        final List<UnaryOperator<Layer>> decorators = new ArrayList<>();
        Spec(LayerType t, int s, String a) { type = t; size = s; activation = a; }
    }
    private final String name;
    private final List<Spec> specs = new ArrayList<>();
    private final List<NetworkObserver> observers = new ArrayList<>();
    private Aspect[] aspects = new Aspect[0];
    private long seed = 42;
    private TrainingStrategy strategy;

    private NeuralNetworkBuilder(String name) { this.name = name; }
    public static NeuralNetworkBuilder create(String name) { return new NeuralNetworkBuilder(name); }

    public NeuralNetworkBuilder seed(long seed) { this.seed = seed; return this; }
    public NeuralNetworkBuilder input(int size) { specs.add(new Spec(LayerType.INPUT, size, "identity")); return this; }
    public NeuralNetworkBuilder hidden(int size, String activation) { specs.add(new Spec(LayerType.HIDDEN, size, activation)); return this; }
    public NeuralNetworkBuilder output(int size, String activation) { specs.add(new Spec(LayerType.OUTPUT, size, activation)); return this; }
    /** Décore la dernière couche déclarée. */
    public NeuralNetworkBuilder decorate(UnaryOperator<Layer> decorator) { last().decorators.add(decorator); return this; }
    public NeuralNetworkBuilder observer(NetworkObserver o) { observers.add(o); return this; }
    public NeuralNetworkBuilder withAspects(Aspect... a) { this.aspects = a; return this; }
    public NeuralNetworkBuilder trainingStrategy(TrainingStrategy s) { this.strategy = s; return this; }

    private Spec last() { if (specs.isEmpty()) throw new IllegalStateException("Aucune couche déclarée"); return specs.get(specs.size() - 1); }

    public NeuralNetworkApi build() {
        validateSpecs();
        Random rnd = new Random(seed);
        List<Layer> layers = new ArrayList<>();
        List<List<Neuron>> neuronsByLayer = new ArrayList<>();
        for (int l = 0; l < specs.size(); l++) {
            Spec sp = specs.get(l);
            List<Neuron> ns = new ArrayList<>();
            for (int i = 0; i < sp.size; i++) {
                ActivationFunction f = ActivationFactory.create(sp.activation);                 // Factory + Strategy
                double bias = sp.type == LayerType.INPUT ? 0.0 : rnd.nextDouble() - 0.5;
                ns.add(new Neuron(l + "" + (i + 1), i, bias, f));
            }
            if (l > 0)                                                                           // connexions totales
                for (Neuron dst : ns)
                    for (Neuron src : neuronsByLayer.get(l - 1)) {
                        Connection c = new Connection(src, dst, rnd.nextDouble());             // W dans [0,1]
                        dst.addIncoming(c); src.addOutgoing(c);
                    }
            neuronsByLayer.add(ns);
            Layer layer = LayerFactory.create(sp.type, layerName(sp.type, l), ns);
            for (UnaryOperator<Layer> d : sp.decorators) layer = d.apply(layer);                 // Decorator
            layers.add(layer);
        }
        NeuralNetwork nn = new NeuralNetwork(name, layers, strategy != null ? strategy : new BackpropagationStrategy(seed));
        for (NetworkObserver o : observers) nn.addObserver(o);
        if (aspects.length == 0) return nn;
        nn.setLayerEnhancer(l -> AopProxy.wrap(l, Layer.class, aspects));                       // Proxy sur les couches
        return AopProxy.wrap((NeuralNetworkApi) nn, NeuralNetworkApi.class, aspects);           // Proxy sur le réseau
    }

    private static String layerName(LayerType t, int idx) {
        return t == LayerType.INPUT ? "InputLayer" : t == LayerType.OUTPUT ? "OutputLayer" : "HiddenLayer#" + idx;
    }
    private void validateSpecs() {
        if (specs.size() < 2) throw new IllegalStateException("Définir au moins input() et output()");
        if (specs.get(0).type != LayerType.INPUT) throw new IllegalStateException("La première couche doit être input()");
        if (specs.get(specs.size() - 1).type != LayerType.OUTPUT) throw new IllegalStateException("La dernière couche doit être output()");
        for (int i = 1; i < specs.size() - 1; i++)
            if (specs.get(i).type != LayerType.HIDDEN) throw new IllegalStateException("Seules les couches cachées sont admises au milieu");
        for (Spec s : specs) if (s.size <= 0) throw new IllegalStateException("Taille de couche invalide");
    }
}
