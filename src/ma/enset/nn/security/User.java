package ma.enset.nn.security;

import java.util.Arrays;
import java.util.HashSet;
import java.util.Set;

public final class User {
    private final String name; private final Set<String> roles;
    public User(String name, String... roles) { this.name = name; this.roles = new HashSet<>(Arrays.asList(roles)); }
    public String getName() { return name; }
    public boolean hasAnyRole(String... wanted) { for (String r : wanted) if (roles.contains(r)) return true; return false; }
    @Override public String toString() { return name + roles; }
}
