package com.ghosteau.generativeterrain.model;

/**
 * The model files are missing, unreadable or inconsistent.
 *
 * <p>The message is written for a server admin (which file, what to do) and is
 * logged as-is; generation stays disabled until the files are fixed and the
 * plugin is reloaded.
 */
public class ModelLoadException extends Exception
{
    private static final long serialVersionUID = 1L;

    /**
     * Creates the exception.
     *
     * @param message admin-facing explanation
     */
    public ModelLoadException(String message)
    {
        super(message);
    }

    /**
     * Creates the exception with an underlying cause.
     *
     * @param message admin-facing explanation
     * @param cause   the original failure
     */
    public ModelLoadException(String message, Throwable cause)
    {
        super(message, cause);
    }
}
