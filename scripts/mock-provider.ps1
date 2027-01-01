# Minimal OpenAI-compatible mock provider for end-to-end testing.
# Listens on 127.0.0.1:11434 and answers /v1/chat/completions.
$listener = New-Object System.Net.HttpListener
$listener.Prefixes.Add("http://127.0.0.1:11434/")
$listener.Start()
Write-Output "mock provider listening on 127.0.0.1:11434"

while ($listener.IsListening) {
    $ctx = $listener.GetContext()
    $req = $ctx.Request
    $res = $ctx.Response

    $reader = New-Object System.IO.StreamReader($req.InputStream)
    $body = $reader.ReadToEnd()
    $reader.Close()

    $payload = @{
        id      = "chatcmpl-mock"
        object  = "chat.completion"
        created = [int][double]::Parse((Get-Date -UFormat %s))
        model   = "local-small"
        choices = @(
            @{
                index         = 0
                message       = @{ role = "assistant"; content = "Mock reply: I remember you said that." }
                finish_reason = "stop"
            }
        )
        usage   = @{ prompt_tokens = 42; completion_tokens = 9; total_tokens = 51 }
    } | ConvertTo-Json -Depth 8

    $bytes = [System.Text.Encoding]::UTF8.GetBytes($payload)
    $res.StatusCode = 200
    $res.ContentType = "application/json"
    $res.ContentLength64 = $bytes.Length
    $res.OutputStream.Write($bytes, 0, $bytes.Length)
    $res.OutputStream.Close()
}
