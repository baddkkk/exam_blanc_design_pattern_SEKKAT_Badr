package ma.enset.nn.security;

public class AccessDeniedException extends SecurityException {
    public AccessDeniedException(String message) { super(message); }
}
