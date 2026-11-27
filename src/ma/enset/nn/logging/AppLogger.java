package ma.enset.nn.logging;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/** PATTERN SINGLETON : un unique journal applicatif (thread-safe, initialisation à la demande). */
public final class AppLogger {
    private static final class Holder { static final AppLogger INSTANCE = new AppLogger(); }
    public static AppLogger getInstance() { return Holder.INSTANCE; }

    private final List<String> entries = Collections.synchronizedList(new ArrayList<>());
    private volatile boolean echo = true;
    private AppLogger() {}

    public void log(String level, String message) {
        String line = String.format("[%s] %s", level, message);
        entries.add(line);
        if (echo) System.out.println(line);
    }
    public void info(String m)  { log("INFO ", m); }
    public void warn(String m)  { log("WARN ", m); }
    public void error(String m) { log("ERROR", m); }
    public void setEcho(boolean echo) { this.echo = echo; }
    public List<String> getEntries() { synchronized (entries) { return new ArrayList<>(entries); } }
    public void clear() { entries.clear(); }
}
