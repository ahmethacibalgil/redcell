#!/bin/sh
# Installs the package from Git into an empty project, as a user would. The workspace's own tests cannot see
# a missing permission or file there.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/repo" "$work/app"
cp -R "$here/core" "$work/repo/core"
cd "$work/repo"
git init -q
git add -A
git -c user.name=test -c user.email=test@example.invalid commit -qm test
# The flags of the command in the README, so that the two cannot drift apart.
flags=$(sed -n 's/^blood pkg add github:[^ ]*@\(v[0-9.]*\) /--tag \1 /p' "$here/README.md")
version=$(sed -n 's/^ *version: "\(.*\)"$/\1/p' "$here/core/package.blood")
case "$flags" in "--tag v$version "*) ;; *) echo "README and package.blood name different versions" >&2; exit 1 ;; esac
git tag "v$version"
cd "$work/app"
cat > package.blood <<'END'
Package { name: "app", entry: "app.main", toolchain: "0.0.26", caps: [.Fs, .Scheduler, .Stdio] }
END
cat > main.blood <<'END'
namespace app

pub fn main() -> u8 fails { redcell.Error, std.sys.IoError } {
    provide { std.sys.Host, std.tasks.PoolTasks } {
        std.sys.write_text("t.csv", "x,y\n1,no\n2,no\n3,yes\n4,yes\n")?
        let t = redcell.read_csv("t.csv", redcell.CsvReader {})?
        let m = redcell.train_wide(t, redcell.Training { target: "y", learner: .Forest { trees: 3 } })?
        redcell.write_model(m, "m.json")?
        let again = redcell.read_model("m.json")?
        std.sys.Stdio.write_out(if again.target() == "y" { "it works\n" } else { "broken\n" })?
        0
    }
}
END
# shellcheck disable=SC2086
blood pkg add "file://$work/repo" $flags
blood check
test "$(blood run app.main)" = "it works"
echo "ok: installs from Git"
