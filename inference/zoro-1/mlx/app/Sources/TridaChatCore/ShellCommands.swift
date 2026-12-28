import Foundation

/// The simple commands inside a shell command line, with quotes, backslashes, paths and wrappers taken off, so
/// that `/bin/rm`, `\rm`, `env rm`, `find -exec rm` and `sh -c 'rm …'` are all seen as `rm`. An approximation of
/// zsh's grammar for `AutoApproval`: it leans towards finding too many commands, which only means asking more.
struct SimpleCommand: Equatable {
    var name: String            // lowercased, without its path: the file system ignores case
    var args: [String]          // $HOME and the home folder are written ~; redirections are words like ">>"
    var piped: Bool             // reads another command's output

    var line: String { ([name] + args).joined(separator: " ") + " " }
}

enum ShellCommands {
    private static let keywords: Set<String> = ["{", "}", "!", "if", "then", "elif", "else", "while", "until", "do",
                                                "noglob", "nocorrect", "-", "coproc"]
    /// Commands that run the command given in their arguments, after options of their own.
    private static let wrappers: Set<String> = ["command", "builtin", "exec", "env", "nohup", "nice", "xargs", "stdbuf",
                                                "timeout", "gtimeout", "caffeinate", "parallel", "arch", "script", "sudo",
                                                "doas", "time"]
    private static let execFlags: Set<String> = ["-exec", "-execdir", "-ok", "-okdir", "-x", "-X", "--exec", "--exec-batch"]
    static let shells: Set<String> = ["sh", "bash", "zsh", "dash", "ksh", "fish"]

    /// The commands in `text`, or nil when it nests or repeats too much to check (which also bounds the time taken).
    static func parse(_ text: String) -> [SimpleCommand]? {
        var parser = Parser()
        parser.parse(text, depth: 0)
        return parser.tooComplex ? nil : parser.out
    }

    private struct Parser {
        static let maxDepth = 8, maxCommands = 300, maxWords = 20_000
        var wordsSeen = 0
        var out: [SimpleCommand] = []
        var tooComplex = false

        mutating func parse(_ text: String, depth: Int) {
            guard depth < Self.maxDepth else { tooComplex = true; return }
            var words: [String] = [], word: String?, piped = false
            let c = Array(text)
            var i = 0
            func endWord() { if let w = word { words.append(w); word = nil } }
            func endCommand(pipe: Bool = false) {
                endWord()
                resolve(words, piped: piped, depth: depth)
                words = []
                piped = pipe
            }
            /// A `$(…)` or backtick substitution starting at `i`: its commands count too.
            func substitution() -> Bool {
                var j: Int
                let start: Int
                if c[i] == "`" {
                    start = i + 1; j = start
                    while j < c.count, c[j] != "`" { j += c[j] == "\\" ? 2 : 1 }
                } else if c[i] == "$", i + 1 < c.count, c[i + 1] == "(" {
                    start = i + 2; j = start
                    var open = 1
                    while j < c.count {
                        if c[j] == "(" { open += 1 } else if c[j] == ")" { open -= 1; if open == 0 { break } }
                        j += 1
                    }
                } else {
                    return false
                }
                j = min(j, c.count)
                parse(String(c[start..<j]), depth: depth + 1)
                word = (word ?? "") + "$()"
                i = j + 1
                return true
            }
            while i < c.count, !tooComplex {
                let ch = c[i]
                switch ch {
                case "\\":
                    if i + 1 < c.count, c[i + 1] != "\n" { word = (word ?? "") + String(c[i + 1]) }
                    i += 2
                case "'":
                    // a quote that never closes (an apostrophe) must not hide what follows; nor may one that pairs up
                    // across lines, as in a heredoc's text
                    guard let end = c[(i + 1)...].firstIndex(of: "'") else { word = (word ?? "") + "'"; i += 1; break }
                    let quoted = String(c[(i + 1)..<end])
                    if quoted.contains(where: \.isNewline) { parse(quoted, depth: depth + 1) }
                    word = (word ?? "") + quoted
                    i = end + 1
                case "\"":
                    word = word ?? ""
                    let start = i + 1, before = word!
                    i = start
                    while i < c.count, c[i] != "\"", !tooComplex {
                        if substitution() { continue }
                        if c[i] == "\\", i + 1 < c.count { i += 1 }
                        word! += String(c[i])
                        i += 1
                    }
                    if i >= c.count {
                        word = before + "\""
                        i = start
                        break
                    }
                    let quoted = String(c[start..<i])
                    if quoted.contains(where: \.isNewline) { parse(quoted, depth: depth + 1) }
                    i += 1
                case "#" where word == nil:
                    while i < c.count, !c[i].isNewline { i += 1 }
                case "`", "$":
                    if !substitution() { word = (word ?? "") + String(ch); i += 1 }
                case ">", "<":
                    if let w = word, !w.isEmpty, w.allSatisfy(\.isNumber) { word = nil }     // 2>file
                    endWord()
                    var op = ""
                    while i < c.count, "<>&|!".contains(c[i]) { op.append(c[i]); i += 1 }
                    words.append(op)
                case "|":
                    let or = i + 1 < c.count && c[i + 1] == "|"
                    endCommand(pipe: !or)
                    i += or || (i + 1 < c.count && c[i + 1] == "&") ? 2 : 1
                case ";", "&", "\n", "\r\n", "(", ")":
                    endCommand()
                    i += 1
                default:
                    if ch.isWhitespace { endWord() } else { word = (word ?? "") + String(ch) }
                    i += 1
                }
            }
            endCommand()
        }

        private mutating func resolve(_ all: [String], piped: Bool, depth: Int) {
            wordsSeen += all.count
            guard depth < Self.maxDepth, out.count < Self.maxCommands, wordsSeen < Self.maxWords else { tooComplex = true; return }
            var start = 0, redirections: [String] = []
            while start < all.count {
                let w = all[start]
                if keywords.contains(w) || w.range(of: #"^[A-Za-z_][A-Za-z0-9_]*\+?="#, options: .regularExpression) != nil {
                    start += 1
                } else if let f = w.first, "<>".contains(f), start + 1 < all.count {      // >file command
                    redirections += all[start...(start + 1)]
                    start += 2
                } else {
                    break
                }
            }
            let words = (all[start...] + redirections).map(tilde)
            guard let first = words.first, !first.isEmpty else { return }
            let name = (first.split(separator: "/").last.map(String.init) ?? first).lowercased()
            let args = Array(words.dropFirst())
            out.append(SimpleCommand(name: name, args: args, piped: piped))
            if wrappers.contains(name) {
                // where the wrapped command starts depends on the wrapper's options: try every word, up to another
                // wrapper, which tries the rest
                for k in args.indices where !tooComplex {
                    resolve(Array(args[k...]), piped: piped, depth: depth + 1)
                    if wrappers.contains(args[k].split(separator: "/").last.map { $0.lowercased() } ?? "") { break }
                }
            } else if name == "find" || name == "fd" {
                for k in args.indices.dropLast() where execFlags.contains(args[k]) && !tooComplex {
                    resolve(Array(args[(k + 1)...]), piped: piped, depth: depth + 1)
                }
            }
            if shells.contains(name) || name == "eval" || wrappers.contains(name) {
                for a in args where a.contains(where: \.isWhitespace) && !tooComplex { parse(a, depth: depth + 1) }
            }
        }
    }

    private static func tilde(_ w: String) -> String {
        for home in ["${HOME}", "$HOME", NSHomeDirectory()] where w.hasPrefix(home) {
            let rest = w.dropFirst(home.count)
            if rest.isEmpty || rest.hasPrefix("/") { return "~" + rest }
        }
        return w
    }
}
