//! Enough of a JSON reader for the golden files and no more. They come from
//! `json.dumps(indent=1)`, which puts every key and every array element on its
//! own line, so the fields can be found by scanning. Pulling in serde to read
//! three test fixtures would be the only dependency in the crate that inference
//! does not need.

pub struct Golden(String);

impl Golden {
    pub fn load(name: &str) -> Golden {
        let path = format!("tests/golden/{name}.json");
        Golden(std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}")))
    }

    /// The row indices the tool sampled. `matmul` and `meta` sit at the same
    /// level and are not rows, hence the parse rather than a prefix test.
    pub fn rows(&self) -> Vec<usize> {
        self.0
            .lines()
            .filter_map(|l| l.strip_prefix(" \"")?.split('"').next()?.parse().ok())
            .collect()
    }

    pub fn section(&self, key: &str) -> &str {
        let head = format!("\n \"{key}\": {{");
        let at = self
            .0
            .find(&head)
            .unwrap_or_else(|| panic!("no section {key}"))
            + head.len();
        let rest = &self.0[at..];
        &rest[..rest.find("\n }").expect("unterminated section")]
    }
}

fn after<'a>(section: &'a str, name: &str) -> &'a str {
    let head = format!("\"{name}\": ");
    let at = section
        .find(&head)
        .unwrap_or_else(|| panic!("no field {name}"))
        + head.len();
    &section[at..]
}

pub fn nums(section: &str, name: &str) -> Vec<f64> {
    let s = after(section, name);
    let s = &s[1..s.find(']').expect("unterminated array")];
    s.split(',')
        .map(|t| t.trim().parse().expect("not a number"))
        .collect()
}

pub fn num(section: &str, name: &str) -> f64 {
    after(section, name)
        .split([',', '\n'])
        .next()
        .unwrap()
        .trim()
        .parse()
        .expect("not a number")
}

pub fn text(section: &str, name: &str) -> String {
    after(section, name)
        .split('"')
        .nth(1)
        .expect("not a string")
        .to_string()
}

pub fn bytes(section: &str, name: &str) -> Vec<u8> {
    let hex = text(section, name);
    (0..hex.len() / 2)
        .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("not hex"))
        .collect()
}
