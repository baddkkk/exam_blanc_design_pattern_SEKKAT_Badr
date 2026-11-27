package ma.enset.nn.aop;

import ma.enset.nn.logging.AppLogger;
import java.util.Arrays;

/** ASPECT de journalisation : trace entrée, sortie, durée et exceptions de chaque méthode interceptée. */
public class LoggingAspect implements Aspect {
    private final AppLogger log = AppLogger.getInstance();

    @Override
    public Object around(Invocation inv) throws Throwable {
        String sig = inv.signature();
        log.info("-> " + sig + "(" + summarize(inv.getArgs()) + ")");
        long t0 = System.nanoTime();
        try {
            Object r = inv.proceed();
            log.info("<- " + sig + " = " + summarize(r) + " [" + (System.nanoTime() - t0) / 1000 + " us]");
            return r;
        } catch (Throwable t) {
            log.error("!! " + sig + " a levé " + t.getClass().getSimpleName() + " : " + t.getMessage());
            throw t;
        }
    }

    static String summarize(Object... values) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < values.length; i++) {
            if (i > 0) sb.append(", ");
            sb.append(one(values[i]));
        }
        return sb.toString();
    }
    private static String one(Object o) {
        if (o == null) return "void/null";
        if (o instanceof double[]) {
            double[] a = (double[]) o;
            return a.length <= 6 ? Arrays.toString(round(a)) : "double[" + a.length + "]";
        }
        if (o instanceof double[][]) return "double[" + ((double[][]) o).length + "][]";
        if (o instanceof java.util.List) return "List(" + ((java.util.List<?>) o).size() + ")";
        if (o instanceof java.lang.reflect.Proxy) return o.getClass().getInterfaces()[0].getSimpleName() + "@proxy";
        return String.valueOf(o);
    }
    private static double[] round(double[] a) {
        double[] r = new double[a.length];
        for (int i = 0; i < a.length; i++) r[i] = Math.round(a[i] * 10000.0) / 10000.0;
        return r;
    }
}
