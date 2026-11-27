package ma.enset.nn.observer;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/** Tableau de bord : observateur concret qui calcule et affiche des statistiques sur l'état du réseau. */
public class Dashboard implements NetworkObserver {
    private final List<String> transitions = new ArrayList<>();
    private String currentState = "N/A";
    private int predictions = 0;
    private int progressEvents = 0;
    private double lastLoss = Double.NaN;
    private int lastEpoch = 0;

    @Override public void onStateChanged(String net, String oldState, String newState) {
        transitions.add(oldState + " -> " + newState);
        currentState = newState;
    }
    @Override public void onTrainingProgress(String net, int epoch, int total, double loss) {
        progressEvents++; lastEpoch = epoch; lastLoss = loss;
    }
    @Override public void onPrediction(String net, double[] in, double[] out) { predictions++; }

    public List<String> getTransitions() { return Collections.unmodifiableList(transitions); }
    public String getCurrentState() { return currentState; }
    public int getPredictionCount() { return predictions; }
    public int getProgressEvents() { return progressEvents; }
    public double getLastLoss() { return lastLoss; }

    public String render() {
        return "+------------- TABLEAU DE BORD -------------+\n"
             + String.format("| Etat courant        : %-18s|%n", currentState)
             + String.format("| Transitions         : %-18d|%n", transitions.size())
             + String.format("| Derniere epoque     : %-18d|%n", lastEpoch)
             + String.format("| Derniere perte      : %-18s|%n", Double.isNaN(lastLoss) ? "-" : String.format("%.5f", lastLoss))
             + String.format("| Predictions servies : %-18d|%n", predictions)
             + "+-------------------------------------------+";
    }
}
