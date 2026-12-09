// SPDX-License-Identifier: GPL-3.0-only
//! Unity C# & Unreal Blueprint -> Pure-Rust (`polymour-sdk`) logic transpiler
//! and standalone migration project generator.
//!
//! This module provides:
//! 1. Unity C# `MonoBehaviour` analysis and transpilation into clean Rust structs
//!    targeting the `PolymourHost` trait, with exact translated vs. TODO line accounting.
//! 2. Unreal Blueprint (T3D `Begin Object Class=/Script/BlueprintGraph.K2Node_*`
//!    or JSON node graph) parsing and execution-graph transpilation into Rust
//!    `on_begin_play` / `on_tick` methods.
//! 3. Standalone Rust crate generation (`<out_dir>/rust_logic/`) plus an itemized
//!    `<out_dir>/MIGRATION_REPORT.md`.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::Path;

use serde_json::Value;

// ============================================================================
// Common Types
// ============================================================================

/// Origin language / representation of a transpiled logic module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceKind {
    UnityCSharp,
    UnrealBlueprint,
}

impl SourceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            SourceKind::UnityCSharp => "Unity C#",
            SourceKind::UnrealBlueprint => "Unreal Blueprint",
        }
    }
}

/// Output of transpiling a single Unity C# script or Unreal Blueprint graph.
#[derive(Debug, Clone, PartialEq)]
pub struct TranspiledRustModule {
    /// Valid snake_case Rust module identifier (e.g. `rotator_and_mover`).
    pub module_name: String,
    /// PascalCase Rust struct identifier (e.g. `RotatorAndMover`).
    pub struct_name: String,
    /// Original source filename or asset path.
    pub source_path: String,
    /// Whether this came from Unity C# or Unreal Blueprint.
    pub source_kind: SourceKind,
    /// Complete generated Rust source code for `src/<module_name>.rs`.
    pub rust_code: String,
    /// Number of logic lines / nodes successfully translated to Rust.
    pub translated_lines: usize,
    /// Number of lines / nodes emitted as `// TODO(migrate): ...`.
    pub todo_lines: usize,
    /// Itemized list of TODO descriptions for reporting.
    pub todos: Vec<String>,
}

impl TranspiledRustModule {
    /// Percentage of statements / nodes translated without requiring manual TODOs.
    pub fn coverage_percent(&self) -> f32 {
        let total = self.translated_lines + self.todo_lines;
        if total == 0 {
            100.0
        } else {
            (self.translated_lines as f32 / total as f32) * 100.0
        }
    }
}

// ============================================================================
// 1. Unity C# MonoBehaviour -> Pure-Rust Transpiler
// ============================================================================

/// A serialized or public field extracted from a Unity C# class.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CSharpField {
    pub name: String,
    pub rust_name: String,
    pub cs_type: String,
    pub rust_type: String,
    pub default_expr: Option<String>,
    pub is_serialized: bool,
}

/// A method extracted from a Unity C# class.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CSharpMethod {
    pub name: String,
    pub params: String,
    pub body_lines: Vec<String>,
}

/// Structural analysis of a Unity C# script.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CSharpScriptAnalysis {
    pub source_file: String,
    pub namespace: Option<String>,
    pub class_name: String,
    pub base_class: Option<String>,
    pub fields: Vec<CSharpField>,
    pub methods: Vec<CSharpMethod>,
}

/// Strip `//` and `/* ... */` comments from C# source while preserving string literals
/// and line structure.
fn strip_csharp_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0;
    let mut in_string = false;
    let mut in_char = false;

    while i < len {
        let b = bytes[i];
        if in_string {
            out.push(b as char);
            if b == b'\\' && i + 1 < len {
                i += 1;
                out.push(bytes[i] as char);
            } else if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if in_char {
            out.push(b as char);
            if b == b'\\' && i + 1 < len {
                i += 1;
                out.push(bytes[i] as char);
            } else if b == b'\'' {
                in_char = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_string = true;
            out.push('"');
            i += 1;
            continue;
        }
        if b == b'\'' {
            in_char = true;
            out.push('\'');
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            if i + 1 < len {
                i += 2;
            }
            continue;
        }
        out.push(b as char);
        i += 1;
    }
    out
}

/// Find the matching closing brace `}` for the `{` at `open_idx`, skipping strings.
fn find_matching_brace(s: &str, open_idx: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut i = open_idx;
    let mut in_string = false;
    let mut in_char = false;

    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if in_char {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'\'' {
                in_char = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'\'' => in_char = true,
            b'{' => depth += 1,
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Map a Unity C# type name to its corresponding Rust type and default value expression.
fn map_cs_type_to_rust(cs_type: &str) -> (&'static str, &'static str) {
    match cs_type.trim() {
        "float" | "Single" => ("f32", "0.0_f32"),
        "double" | "Double" => ("f64", "0.0_f64"),
        "int" | "Int32" => ("i32", "0"),
        "uint" | "UInt32" => ("u32", "0"),
        "long" | "Int64" => ("i64", "0"),
        "bool" | "Boolean" => ("bool", "false"),
        "string" | "String" => ("String", "String::new()"),
        "Vector3" => ("[f32; 3]", "[0.0_f32; 3]"),
        "Vector2" => ("[f32; 2]", "[0.0_f32; 2]"),
        "Quaternion" => ("[f32; 4]", "[0.0_f32, 0.0_f32, 0.0_f32, 1.0_f32]"),
        "Color" | "Color32" => ("[f32; 4]", "[1.0_f32, 1.0_f32, 1.0_f32, 1.0_f32]"),
        "GameObject" | "Transform" => ("Option<String>", "None"),
        _ => ("Option<String>", "None"),
    }
}

/// Convert a C# field initializer expression into a valid Rust expression.
fn translate_cs_default_value(cs_type: &str, raw: &str) -> String {
    let v = raw.trim();
    match cs_type.trim() {
        "float" | "Single" => normalize_cs_float_literal(v),
        "double" | "Double" => {
            let s = v.trim_end_matches(['d', 'D', 'f', 'F']);
            if s.contains('.') {
                format!("{s}_f64")
            } else {
                format!("{s}.0_f64")
            }
        }
        "int" | "Int32" | "uint" | "UInt32" | "long" | "Int64" => v.to_string(),
        "bool" | "Boolean" => {
            if v == "true" || v == "false" {
                v.to_string()
            } else {
                "false".to_string()
            }
        }
        "string" | "String" => {
            if v.starts_with('"') && v.ends_with('"') {
                format!("{v}.to_string()")
            } else if v == "null" || v == "string.Empty" {
                "String::new()".to_string()
            } else {
                format!("String::from({v})")
            }
        }
        "Vector3" => translate_vector3_literal(v),
        "Vector2" => translate_vector2_literal(v),
        "Quaternion" => {
            if v == "Quaternion.identity" {
                "[0.0_f32, 0.0_f32, 0.0_f32, 1.0_f32]".to_string()
            } else if let Some(inner) = strip_ctor_args(v, "new Quaternion") {
                let parts = split_top_level_args(inner);
                if parts.len() == 4 {
                    format!(
                        "[{}, {}, {}, {}]",
                        normalize_cs_float_literal(parts[0]),
                        normalize_cs_float_literal(parts[1]),
                        normalize_cs_float_literal(parts[2]),
                        normalize_cs_float_literal(parts[3])
                    )
                } else {
                    "[0.0_f32, 0.0_f32, 0.0_f32, 1.0_f32]".to_string()
                }
            } else {
                "[0.0_f32, 0.0_f32, 0.0_f32, 1.0_f32]".to_string()
            }
        }
        "Color" | "Color32" => translate_color_literal(v),
        _ => {
            if v == "null" {
                "None".to_string()
            } else if v.starts_with('"') && v.ends_with('"') {
                format!("Some({v}.to_string())")
            } else {
                "None".to_string()
            }
        }
    }
}

fn translate_vector3_literal(v: &str) -> String {
    match v.trim() {
        "Vector3.zero" => "[0.0_f32, 0.0_f32, 0.0_f32]".to_string(),
        "Vector3.one" => "[1.0_f32, 1.0_f32, 1.0_f32]".to_string(),
        "Vector3.up" => "[0.0_f32, 1.0_f32, 0.0_f32]".to_string(),
        "Vector3.down" => "[0.0_f32, -1.0_f32, 0.0_f32]".to_string(),
        "Vector3.left" => "[-1.0_f32, 0.0_f32, 0.0_f32]".to_string(),
        "Vector3.right" => "[1.0_f32, 0.0_f32, 0.0_f32]".to_string(),
        "Vector3.forward" => "[0.0_f32, 0.0_f32, 1.0_f32]".to_string(),
        "Vector3.back" => "[0.0_f32, 0.0_f32, -1.0_f32]".to_string(),
        other => {
            if let Some(inner) = strip_ctor_args(other, "new Vector3") {
                let parts = split_top_level_args(inner);
                if parts.len() == 3 {
                    return format!(
                        "[{}, {}, {}]",
                        normalize_cs_float_literal(parts[0]),
                        normalize_cs_float_literal(parts[1]),
                        normalize_cs_float_literal(parts[2])
                    );
                } else if parts.len() == 2 {
                    return format!(
                        "[{}, {}, 0.0_f32]",
                        normalize_cs_float_literal(parts[0]),
                        normalize_cs_float_literal(parts[1])
                    );
                }
            }
            "[0.0_f32; 3]".to_string()
        }
    }
}

fn translate_vector2_literal(v: &str) -> String {
    match v.trim() {
        "Vector2.zero" => "[0.0_f32, 0.0_f32]".to_string(),
        "Vector2.one" => "[1.0_f32, 1.0_f32]".to_string(),
        "Vector2.up" => "[0.0_f32, 1.0_f32]".to_string(),
        "Vector2.down" => "[0.0_f32, -1.0_f32]".to_string(),
        "Vector2.left" => "[-1.0_f32, 0.0_f32]".to_string(),
        "Vector2.right" => "[1.0_f32, 0.0_f32]".to_string(),
        other => {
            if let Some(inner) = strip_ctor_args(other, "new Vector2") {
                let parts = split_top_level_args(inner);
                if parts.len() == 2 {
                    return format!(
                        "[{}, {}]",
                        normalize_cs_float_literal(parts[0]),
                        normalize_cs_float_literal(parts[1])
                    );
                }
            }
            "[0.0_f32; 2]".to_string()
        }
    }
}

fn translate_color_literal(v: &str) -> String {
    match v.trim() {
        "Color.white" => "[1.0_f32, 1.0_f32, 1.0_f32, 1.0_f32]".to_string(),
        "Color.black" => "[0.0_f32, 0.0_f32, 0.0_f32, 1.0_f32]".to_string(),
        "Color.red" => "[1.0_f32, 0.0_f32, 0.0_f32, 1.0_f32]".to_string(),
        "Color.green" => "[0.0_f32, 1.0_f32, 0.0_f32, 1.0_f32]".to_string(),
        "Color.blue" => "[0.0_f32, 0.0_f32, 1.0_f32, 1.0_f32]".to_string(),
        "Color.clear" => "[0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32]".to_string(),
        other => {
            if let Some(inner) = strip_ctor_args(other, "new Color") {
                let parts = split_top_level_args(inner);
                if parts.len() == 4 {
                    return format!(
                        "[{}, {}, {}, {}]",
                        normalize_cs_float_literal(parts[0]),
                        normalize_cs_float_literal(parts[1]),
                        normalize_cs_float_literal(parts[2]),
                        normalize_cs_float_literal(parts[3])
                    );
                } else if parts.len() == 3 {
                    return format!(
                        "[{}, {}, {}, 1.0_f32]",
                        normalize_cs_float_literal(parts[0]),
                        normalize_cs_float_literal(parts[1]),
                        normalize_cs_float_literal(parts[2])
                    );
                }
            }
            "[1.0_f32, 1.0_f32, 1.0_f32, 1.0_f32]".to_string()
        }
    }
}

fn strip_ctor_args<'a>(expr: &'a str, prefix: &str) -> Option<&'a str> {
    let trimmed = expr.trim();
    let rest = trimmed.strip_prefix(prefix)?.trim();
    rest.strip_prefix('(')?.strip_suffix(')')
}

fn normalize_cs_float_literal(raw: &str) -> String {
    let s = raw.trim();
    if s.is_empty() {
        return "0.0_f32".to_string();
    }
    let stripped = s.trim_end_matches(['f', 'F']);
    let (sign, num) = if let Some(rest) = stripped.strip_prefix('-') {
        ("-", rest)
    } else if let Some(rest) = stripped.strip_prefix('+') {
        ("", rest)
    } else {
        ("", stripped)
    };
    let is_numeric = !num.is_empty() && num.bytes().all(|b| b.is_ascii_digit() || b == b'.');
    if !is_numeric {
        return s.to_string();
    }
    if let Some(rest) = num.strip_prefix('.') {
        format!("{sign}0.{rest}_f32")
    } else if num.ends_with('.') {
        format!("{sign}{num}0_f32")
    } else if num.contains('.') {
        format!("{sign}{num}_f32")
    } else {
        format!("{sign}{num}.0_f32")
    }
}

/// Split comma-separated arguments at parenthesis/bracket/brace depth 0, respecting strings.
fn split_top_level_args(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut in_string = false;
    let mut start = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                parts.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    let tail = s[start..].trim();
    if !tail.is_empty() || !parts.is_empty() {
        parts.push(tail);
    }
    parts
}

/// Analyze a Unity C# script and extract its namespace, class name, fields, and methods.
pub fn analyze_unity_csharp(source: &str, filename: &str) -> CSharpScriptAnalysis {
    let clean = strip_csharp_comments(source);

    // Detect namespace (either `namespace Foo.Bar {` or `namespace Foo.Bar;`).
    let namespace = extract_namespace(&clean);

    // Find class declaration.
    let (class_name, base_class, class_body) = extract_class_block(&clean, filename);

    let mut fields = Vec::new();
    let mut methods = Vec::new();

    if let Some(body) = class_body {
        parse_class_members(body, &mut fields, &mut methods);
    }

    CSharpScriptAnalysis {
        source_file: filename.to_string(),
        namespace,
        class_name,
        base_class,
        fields,
        methods,
    }
}

fn extract_namespace(clean: &str) -> Option<String> {
    for line in clean.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("namespace ") {
            let ns = rest
                .trim_end_matches('{')
                .trim_end_matches(';')
                .trim();
            if !ns.is_empty() {
                return Some(ns.to_string());
            }
        }
    }
    None
}

fn extract_class_block<'a>(
    clean: &'a str,
    filename: &str,
) -> (String, Option<String>, Option<&'a str>) {
    // Search for `class <Name>` token outside string literals.
    let bytes = clean.as_bytes();
    let mut i = 0;
    while i + 6 < bytes.len() {
        if &clean[i..i + 6] == "class "
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_')
        {
            let after_class = &clean[i + 6..];
            if let Some(brace_rel) = after_class.find('{') {
                let header = after_class[..brace_rel].trim();
                let (name, base) = if let Some((left, right)) = header.split_once(':') {
                    let base_first = right.split(',').next().unwrap_or("").trim();
                    (
                        left.split_whitespace().next().unwrap_or("").trim().to_string(),
                        if base_first.is_empty() {
                            None
                        } else {
                            Some(base_first.to_string())
                        },
                    )
                } else {
                    (
                        header.split_whitespace().next().unwrap_or("").trim().to_string(),
                        None,
                    )
                };
                let open_idx = i + 6 + brace_rel;
                if let Some(close_idx) = find_matching_brace(clean, open_idx) {
                    let body = &clean[open_idx + 1..close_idx];
                    let fallback = stem_pascal(filename);
                    let final_name = if name.is_empty() { fallback } else { name };
                    return (final_name, base, Some(body));
                }
            }
        }
        i += 1;
    }

    (stem_pascal(filename), None, None)
}

fn parse_class_members(
    body: &str,
    fields: &mut Vec<CSharpField>,
    methods: &mut Vec<CSharpMethod>,
) {
    let bytes = body.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut pending_serialize_field = false;

    while i < len {
        // Skip whitespace.
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            break;
        }

        // Handle attributes `[SerializeField]`, `[Range(0, 10)]`, etc.
        if bytes[i] == b'[' {
            let start = i;
            let mut depth = 0usize;
            while i < len {
                if bytes[i] == b'[' {
                    depth += 1;
                } else if bytes[i] == b']' {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        i += 1;
                        break;
                    }
                }
                i += 1;
            }
            let attr = &body[start..i];
            if attr.contains("SerializeField") {
                pending_serialize_field = true;
            }
            continue;
        }

        // Scan until `;` or `{` at depth 0 (outside strings/parens).
        let stmt_start = i;
        let mut paren_depth = 0usize;
        let mut in_string = false;
        let mut delim = None;

        while i < len {
            let b = bytes[i];
            if in_string {
                if b == b'\\' && i + 1 < len {
                    i += 2;
                    continue;
                }
                if b == b'"' {
                    in_string = false;
                }
                i += 1;
                continue;
            }
            match b {
                b'"' => in_string = true,
                b'(' => paren_depth += 1,
                b')' => paren_depth = paren_depth.saturating_sub(1),
                b';' if paren_depth == 0 => {
                    delim = Some(b';');
                    break;
                }
                b'{' if paren_depth == 0 => {
                    delim = Some(b'{');
                    break;
                }
                _ => {}
            }
            i += 1;
        }

        let header = body[stmt_start..i].trim();
        match delim {
            Some(b';') => {
                i += 1;
                if let Some(field) = parse_csharp_field(header, pending_serialize_field) {
                    fields.push(field);
                }
                pending_serialize_field = false;
            }
            Some(b'{') => {
                let open_idx = i;
                let close_idx = find_matching_brace(body, open_idx).unwrap_or(len - 1);
                let inner = if close_idx > open_idx {
                    &body[open_idx + 1..close_idx]
                } else {
                    ""
                };
                i = (close_idx + 1).min(len);
                if let Some(method) = parse_csharp_method(header, inner) {
                    methods.push(method);
                }
                pending_serialize_field = false;
            }
            _ => break,
        }
    }
}

fn parse_csharp_field(stmt: &str, had_serialize_attr: bool) -> Option<CSharpField> {
    if stmt.is_empty() || stmt.contains('(') {
        // Check if '(' only appears in initializer `= new Vector3(...)`
        let eq_pos = stmt.find('=')?;
        let lhs = &stmt[..eq_pos];
        if lhs.contains('(') {
            return None;
        }
    }

    let (lhs, rhs) = match stmt.split_once('=') {
        Some((l, r)) => (l.trim(), Some(r.trim())),
        None => (stmt.trim(), None),
    };

    let tokens: Vec<&str> = lhs.split_whitespace().collect();
    if tokens.len() < 2 {
        return None;
    }

    let mut is_public = false;
    let mut is_const_or_static = false;
    let mut non_mod = Vec::new();
    for &tok in &tokens {
        match tok {
            "public" => is_public = true,
            "private" | "protected" | "internal" | "readonly" | "volatile" | "new" => {}
            "static" | "const" => is_const_or_static = true,
            _ => non_mod.push(tok),
        }
    }

    if is_const_or_static || non_mod.len() < 2 {
        return None;
    }

    let is_serialized = had_serialize_attr || is_public;
    let name = non_mod.pop()?.to_string();
    let cs_type = non_mod.join(" ");
    let (rust_type, default_fallback) = map_cs_type_to_rust(&cs_type);

    let default_expr = match rhs {
        Some(expr) if !expr.is_empty() => Some(translate_cs_default_value(&cs_type, expr)),
        _ => Some(default_fallback.to_string()),
    };

    Some(CSharpField {
        rust_name: to_snake_case(&name),
        name,
        cs_type,
        rust_type: rust_type.to_string(),
        default_expr,
        is_serialized,
    })
}

fn parse_csharp_method(header: &str, inner: &str) -> Option<CSharpMethod> {
    let open_paren = header.find('(')?;
    let close_paren = header.rfind(')')?;
    if close_paren < open_paren {
        return None;
    }
    let before_paren = header[..open_paren].trim();
    let params = header[open_paren + 1..close_paren].trim().to_string();

    let name = before_paren.split_whitespace().last()?.to_string();
    // Skip properties/indexers or malformed headers.
    if name.is_empty() || !name.chars().next().unwrap().is_alphabetic() {
        return None;
    }

    let body_lines: Vec<String> = inner
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();

    Some(CSharpMethod {
        name,
        params,
        body_lines,
    })
}

/// Transpile a Unity C# `MonoBehaviour` script into a pure-Rust module targeting `PolymourHost`.
pub fn transpile_unity_csharp(source: &str, filename: &str) -> TranspiledRustModule {
    let analysis = analyze_unity_csharp(source, filename);
    let struct_name = sanitize_pascal_ident(&analysis.class_name);
    let module_name = to_snake_case(&struct_name);

    // Map C# field name -> (rust_field_name, rust_type)
    let mut field_map: HashMap<String, (String, String)> = HashMap::new();
    for f in &analysis.fields {
        field_map.insert(f.name.clone(), (f.rust_name.clone(), f.rust_type.clone()));
    }

    let mut translated_lines = 0usize;
    let mut todo_lines = 0usize;
    let mut todos = Vec::new();

    let mut out = String::new();
    let _ = writeln!(
        out,
        "//! Auto-transpiled from Unity C# `{}`.",
        analysis.source_file
    );
    if let Some(ns) = &analysis.namespace {
        let _ = writeln!(out, "//! Original namespace: `{ns}`.");
    }
    let _ = writeln!(out, "#![allow(unused_variables, unused_mut, dead_code)]");
    let _ = writeln!(out);
    let _ = writeln!(out, "use crate::host::{{MigratedBehaviour, PolymourHost, lerp_f32, vec2_add, vec2_scale, vec3_add, vec3_scale, vec3_sub}};");
    let _ = writeln!(out);

    // Struct definition
    let _ = writeln!(out, "#[derive(Debug, Clone)]");
    let _ = writeln!(out, "pub struct {struct_name} {{");
    let _ = writeln!(out, "    pub entity: String,");
    for f in &analysis.fields {
        let vis = if f.is_serialized { "pub " } else { "" };
        let _ = writeln!(
            out,
            "    {vis}{}: {}, // C#: {}",
            f.rust_name, f.rust_type, f.cs_type
        );
    }
    let _ = writeln!(out, "}}");
    let _ = writeln!(out);

    // Default implementation
    let _ = writeln!(out, "impl Default for {struct_name} {{");
    let _ = writeln!(out, "    fn default() -> Self {{");
    let _ = writeln!(out, "        Self {{");
    let _ = writeln!(out, "            entity: \"{struct_name}\".to_string(),");
    for f in &analysis.fields {
        let def = f.default_expr.as_deref().unwrap_or("Default::default()");
        let _ = writeln!(out, "            {}: {def},", f.rust_name);
    }
    let _ = writeln!(out, "        }}");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "}}");
    let _ = writeln!(out);

    // Lookup lifecycle methods
    let awake_m = analysis.methods.iter().find(|m| m.name == "Awake");
    let start_m = analysis.methods.iter().find(|m| m.name == "Start");
    let update_m = analysis.methods.iter().find(|m| m.name == "Update");
    let fixed_m = analysis.methods.iter().find(|m| m.name == "FixedUpdate");
    let collision_m = analysis
        .methods
        .iter()
        .find(|m| m.name == "OnCollisionEnter");

    let _ = writeln!(out, "impl {struct_name} {{");

    if let Some(m) = awake_m {
        let _ = writeln!(out, "    pub fn awake(&mut self, ctx: &mut dyn PolymourHost) {{");
        emit_translated_cs_body(
            &m.body_lines,
            &field_map,
            false,
            &mut out,
            &mut translated_lines,
            &mut todo_lines,
            &mut todos,
        );
        let _ = writeln!(out, "    }}");
        let _ = writeln!(out);
    }

    // Always emit start / update / fixed_update so callers have a uniform API.
    let _ = writeln!(out, "    pub fn start(&mut self, ctx: &mut dyn PolymourHost) {{");
    if let Some(m) = start_m {
        emit_translated_cs_body(
            &m.body_lines,
            &field_map,
            false,
            &mut out,
            &mut translated_lines,
            &mut todo_lines,
            &mut todos,
        );
    }
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out);

    let _ = writeln!(
        out,
        "    pub fn update(&mut self, ctx: &mut dyn PolymourHost, dt: f32) {{"
    );
    if let Some(m) = update_m {
        emit_translated_cs_body(
            &m.body_lines,
            &field_map,
            true,
            &mut out,
            &mut translated_lines,
            &mut todo_lines,
            &mut todos,
        );
    }
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out);

    let _ = writeln!(
        out,
        "    pub fn fixed_update(&mut self, ctx: &mut dyn PolymourHost, dt: f32) {{"
    );
    if let Some(m) = fixed_m {
        emit_translated_cs_body(
            &m.body_lines,
            &field_map,
            true,
            &mut out,
            &mut translated_lines,
            &mut todo_lines,
            &mut todos,
        );
    }
    let _ = writeln!(out, "    }}");

    if let Some(m) = collision_m {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "    pub fn on_collision_enter(&mut self, ctx: &mut dyn PolymourHost, other: &str) {{"
        );
        emit_translated_cs_body(
            &m.body_lines,
            &field_map,
            false,
            &mut out,
            &mut translated_lines,
            &mut todo_lines,
            &mut todos,
        );
        let _ = writeln!(out, "    }}");
    }

    let _ = writeln!(out, "}}");
    let _ = writeln!(out);

    // Trait implementation for registry
    let _ = writeln!(out, "impl MigratedBehaviour for {struct_name} {{");
    let _ = writeln!(out, "    fn entity_name(&self) -> &str {{");
    let _ = writeln!(out, "        &self.entity");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "    fn start(&mut self, ctx: &mut dyn PolymourHost) {{");
    let _ = writeln!(out, "        {struct_name}::start(self, ctx);");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "    fn update(&mut self, ctx: &mut dyn PolymourHost, dt: f32) {{");
    let _ = writeln!(out, "        {struct_name}::update(self, ctx, dt);");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(
        out,
        "    fn fixed_update(&mut self, ctx: &mut dyn PolymourHost, dt: f32) {{"
    );
    let _ = writeln!(out, "        {struct_name}::fixed_update(self, ctx, dt);");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "}}");

    TranspiledRustModule {
        module_name,
        struct_name,
        source_path: filename.to_string(),
        source_kind: SourceKind::UnityCSharp,
        rust_code: out,
        translated_lines,
        todo_lines,
        todos,
    }
}

fn emit_translated_cs_body(
    lines: &[String],
    field_map: &HashMap<String, (String, String)>,
    has_dt: bool,
    out: &mut String,
    translated_lines: &mut usize,
    todo_lines: &mut usize,
    todos: &mut Vec<String>,
) {
    let mut indent = 2usize; // 8 spaces
    let mut locals: HashMap<String, String> = HashMap::new(); // name -> rust_type

    for raw_line in lines {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }

        // Pure brace lines adjust indentation and count as structural (not TODO).
        if line == "{" {
            indent += 1;
            continue;
        }
        if line == "}" {
            indent = indent.saturating_sub(1).max(2);
            let _ = writeln!(out, "{}}}", "    ".repeat(indent));
            continue;
        }
        if line.starts_with("} else if") {
            indent = indent.saturating_sub(1).max(2);
            if let Some(cond) = extract_paren_condition(line) {
                let cond_rs = translate_cs_expr(cond, field_map, &locals, has_dt);
                let _ = writeln!(out, "{}}} else if {cond_rs} {{", "    ".repeat(indent));
                indent += 1;
                *translated_lines += 1;
                continue;
            }
        }
        if line == "} else {" || line == "} else" || line == "else {" || line == "else" {
            if line.starts_with('}') {
                indent = indent.saturating_sub(1).max(2);
                let _ = writeln!(out, "{}}} else {{", "    ".repeat(indent));
            } else {
                let _ = writeln!(out, "{}else {{", "    ".repeat(indent));
            }
            indent += 1;
            *translated_lines += 1;
            continue;
        }

        // Control flow `if (...) {` or single-line `if (...) stmt;`
        if line.starts_with("if ") || line.starts_with("if(") {
            if let Some((cond, after)) = split_if_statement(line) {
                let cond_rs = translate_cs_expr(cond, field_map, &locals, has_dt);
                let pad = "    ".repeat(indent);
                if after.is_empty() || after == "{" {
                    let _ = writeln!(out, "{pad}if {cond_rs} {{");
                    indent += 1;
                    *translated_lines += 1;
                    continue;
                } else {
                    let _ = writeln!(out, "{pad}if {cond_rs} {{");
                    *translated_lines += 1;
                    match translate_cs_statement(after, field_map, &mut locals, has_dt) {
                        Some(rs) => {
                            let _ = writeln!(out, "{}    {rs}", pad);
                            *translated_lines += 1;
                        }
                        None => {
                            let _ = writeln!(out, "{}    // TODO(migrate): {after}", pad);
                            *todo_lines += 1;
                            todos.push(after.to_string());
                        }
                    }
                    let _ = writeln!(out, "{pad}}}");
                    continue;
                }
            }
        }

        let pad = "    ".repeat(indent);
        match translate_cs_statement(line, field_map, &mut locals, has_dt) {
            Some(rs) => {
                let _ = writeln!(out, "{pad}{rs}");
                *translated_lines += 1;
            }
            None => {
                let _ = writeln!(out, "{pad}// TODO(migrate): {line}");
                *todo_lines += 1;
                todos.push(line.to_string());
            }
        }
    }
}

fn split_if_statement(line: &str) -> Option<(&str, &str)> {
    let open = line.find('(')?;
    let bytes = line.as_bytes();
    let mut depth = 0usize;
    let mut in_string = false;
    let mut i = open;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'(' => depth += 1,
            b')' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    let cond = line[open + 1..i].trim();
                    let after = line[i + 1..].trim();
                    return Some((cond, after));
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn extract_paren_condition(line: &str) -> Option<&str> {
    split_if_statement(line).map(|(c, _)| c)
}

/// Translate a single C# statement (ending with `;` or without) into Rust.
/// Returns `None` if the statement uses unrecognized Unity/C# APIs.
fn translate_cs_statement(
    raw: &str,
    field_map: &HashMap<String, (String, String)>,
    locals: &mut HashMap<String, String>,
    has_dt: bool,
) -> Option<String> {
    let stmt = raw.trim().trim_end_matches(';').trim();
    if stmt.is_empty() {
        return Some(String::new());
    }
    if stmt == "return" {
        return Some("return;".to_string());
    }

    // 1. transform.Translate(...)
    if let Some(args_str) = strip_call_args(stmt, "transform.Translate") {
        let args = split_top_level_args(args_str);
        if args.len() == 3 {
            let x = translate_cs_expr(args[0], field_map, locals, has_dt);
            let y = translate_cs_expr(args[1], field_map, locals, has_dt);
            let z = translate_cs_expr(args[2], field_map, locals, has_dt);
            return Some(format!(
                "ctx.translate_object(&self.entity, [{x}, {y}, {z}]);"
            ));
        } else if args.len() == 1 || args.len() == 2 {
            // Optional 2nd arg is Space.Self / Space.World
            let vec_expr = translate_cs_vec3_expr(args[0], field_map, locals, has_dt);
            return Some(format!("ctx.translate_object(&self.entity, {vec_expr});"));
        }
    }

    // 2. transform.Rotate(...)
    if let Some(args_str) = strip_call_args(stmt, "transform.Rotate") {
        let args = split_top_level_args(args_str);
        if args.len() == 3 {
            let x = translate_cs_expr(args[0], field_map, locals, has_dt);
            let y = translate_cs_expr(args[1], field_map, locals, has_dt);
            let z = translate_cs_expr(args[2], field_map, locals, has_dt);
            return Some(format!(
                "ctx.rotate_object_deg(&self.entity, [{x}, {y}, {z}]);"
            ));
        } else if args.len() == 1 || args.len() == 2 {
            let vec_expr = translate_cs_vec3_expr(args[0], field_map, locals, has_dt);
            return Some(format!("ctx.rotate_object_deg(&self.entity, {vec_expr});"));
        }
    }

    // 3. transform.position = ...
    if let Some(rhs) = stmt.strip_prefix("transform.position") {
        let rhs = rhs.trim();
        if let Some(expr) = rhs.strip_prefix('=') {
            if !expr.starts_with('=') {
                let vec_expr = translate_cs_vec3_expr(expr.trim(), field_map, locals, has_dt);
                return Some(format!(
                    "ctx.set_object_position(&self.entity, {vec_expr});"
                ));
            }
        }
    }

    // 4. Debug.Log / Debug.LogWarning / Debug.LogError
    for (prefix, tag) in [
        ("Debug.Log", ""),
        ("Debug.LogWarning", "[WARN] "),
        ("Debug.LogError", "[ERROR] "),
    ] {
        if let Some(args_str) = strip_call_args(stmt, prefix) {
            let trimmed = args_str.trim();
            if trimmed.starts_with('"') && trimmed.ends_with('"') && !trimmed[1..trimmed.len() - 1].contains('"') {
                let inner = &trimmed[1..trimmed.len() - 1];
                return Some(format!("eprintln!(\"{tag}{inner}\");"));
            }
            let expr = translate_cs_expr(trimmed, field_map, locals, has_dt);
            return Some(format!("eprintln!(\"{tag}{{:?}}\", {expr});"));
        }
    }

    // 5. Local variable declaration: `<type> <name> = <expr>`
    for cs_ty in ["float", "double", "int", "bool", "string", "Vector3", "Vector2", "var"] {
        if let Some(rest) = stmt.strip_prefix(cs_ty) {
            if rest.starts_with(char::is_whitespace) {
                if let Some((lhs, rhs)) = rest.trim().split_once('=') {
                    let var_name = lhs.trim();
                    if is_simple_ident(var_name) {
                        let rust_var = to_snake_case(var_name);
                        let is_vec3 = cs_ty == "Vector3"
                            || rhs.contains("Vector3")
                            || is_vec3_expr(rhs, field_map, locals);
                        let rhs_rs = if is_vec3 {
                            translate_cs_vec3_expr(rhs.trim(), field_map, locals, has_dt)
                        } else {
                            translate_cs_expr(rhs.trim(), field_map, locals, has_dt)
                        };
                        let rust_ty = if cs_ty == "var" {
                            if is_vec3 {
                                "[f32; 3]".to_string()
                            } else {
                                String::new()
                            }
                        } else {
                            map_cs_type_to_rust(cs_ty).0.to_string()
                        };
                        locals.insert(var_name.to_string(), rust_ty.clone());
                        if rust_ty.is_empty() {
                            return Some(format!("let mut {rust_var} = {rhs_rs};"));
                        } else {
                            return Some(format!("let mut {rust_var}: {rust_ty} = {rhs_rs};"));
                        }
                    }
                }
            }
        }
    }

    // 6. Simple assignment or compound assignment to known field or local
    for op in ["+=", "-=", "*=", "/=", "="] {
        if let Some((lhs, rhs)) = stmt.split_once(op) {
            if op == "=" && (lhs.ends_with('!') || lhs.ends_with('<') || lhs.ends_with('>') || rhs.starts_with('=')) {
                continue;
            }
            let lhs_t = lhs.trim();
            if is_simple_ident(lhs_t) {
                let target = if let Some((rf, _)) = field_map.get(lhs_t) {
                    format!("self.{rf}")
                } else if locals.contains_key(lhs_t) {
                    to_snake_case(lhs_t)
                } else {
                    continue;
                };
                let rhs_rs = translate_cs_expr(rhs.trim(), field_map, locals, has_dt);
                return Some(format!("{target} {op} {rhs_rs};"));
            }
        }
    }

    None
}

fn strip_call_args<'a>(stmt: &'a str, fn_name: &str) -> Option<&'a str> {
    let rest = stmt.trim().strip_prefix(fn_name)?.trim();
    rest.strip_prefix('(')?.strip_suffix(')')
}

fn is_simple_ident(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_alphanumeric() || c == '_')
}

fn is_vec3_expr(
    expr: &str,
    field_map: &HashMap<String, (String, String)>,
    locals: &HashMap<String, String>,
) -> bool {
    let t = expr.trim();
    if t.contains("Vector3") {
        return true;
    }
    for (name, (_, ty)) in field_map {
        if ty == "[f32; 3]" && contains_ident(t, name) {
            return true;
        }
    }
    for (name, ty) in locals {
        if ty == "[f32; 3]" && contains_ident(t, name) {
            return true;
        }
    }
    false
}

fn contains_ident(haystack: &str, ident: &str) -> bool {
    let bytes = haystack.as_bytes();
    let needle = ident.as_bytes();
    if needle.is_empty() || needle.len() > bytes.len() {
        return false;
    }
    let mut i = 0;
    while i + needle.len() <= bytes.len() {
        if &bytes[i..i + needle.len()] == needle {
            let before_ok = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            let after_ok = i + needle.len() == bytes.len()
                || !(bytes[i + needle.len()].is_ascii_alphanumeric()
                    || bytes[i + needle.len()] == b'_');
            if before_ok && after_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Translate a C# expression expected to produce a `[f32; 3]` vector.
/// Handles `dir * speed * Time.deltaTime` -> `vec3_scale(dir, speed * dt)`.
fn translate_cs_vec3_expr(
    expr: &str,
    field_map: &HashMap<String, (String, String)>,
    locals: &HashMap<String, String>,
    has_dt: bool,
) -> String {
    let trimmed = expr.trim();

    // Direct Vector3 literal or `new Vector3(x, y, z)`
    if let Some(inner) = strip_ctor_args(trimmed, "new Vector3") {
        let parts = split_top_level_args(inner);
        if parts.len() == 3 {
            return format!(
                "[{}, {}, {}]",
                translate_cs_expr(parts[0], field_map, locals, has_dt),
                translate_cs_expr(parts[1], field_map, locals, has_dt),
                translate_cs_expr(parts[2], field_map, locals, has_dt),
            );
        }
    }

    // Split top-level `*` factors to detect `vec * scalar * scalar`
    let factors = split_top_level_op(trimmed, b'*');
    if factors.len() >= 2 {
        let mut vec_part = None;
        let mut scalars = Vec::new();
        for f in &factors {
            if vec_part.is_none() && is_vec3_expr(f, field_map, locals) {
                vec_part = Some(translate_cs_expr(f, field_map, locals, has_dt));
            } else {
                scalars.push(translate_cs_expr(f, field_map, locals, has_dt));
            }
        }
        if let Some(vp) = vec_part {
            if !scalars.is_empty() {
                return format!("vec3_scale({vp}, {})", scalars.join(" * "));
            }
        }
    }

    translate_cs_expr(trimmed, field_map, locals, has_dt)
}

fn split_top_level_op(s: &str, op: u8) -> Vec<&str> {
    let mut parts = Vec::new();
    let bytes = s.as_bytes();
    let mut depth = 0usize;
    let mut in_string = false;
    let mut start = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            x if x == op && depth == 0 => {
                parts.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

/// Translate a general Unity C# expression into valid Rust.
fn translate_cs_expr(
    raw: &str,
    field_map: &HashMap<String, (String, String)>,
    locals: &HashMap<String, String>,
    has_dt: bool,
) -> String {
    let mut s = raw.trim().to_string();

    // 1. Replace Input.GetKey(KeyCode.X) / GetKeyDown / GetKeyUp
    s = replace_input_key_call(&s, "Input.GetKeyDown", "ctx.key_pressed");
    s = replace_input_key_call(&s, "Input.GetKeyUp", "ctx.key_released");
    s = replace_input_key_call(&s, "Input.GetKey", "ctx.key_down");

    // 2. Replace Input.GetAxis("...") / Input.GetAxisRaw("...")
    s = s.replace("Input.GetAxisRaw(", "ctx.axis(");
    s = s.replace("Input.GetAxis(", "ctx.axis(");

    // 3. Replace Time.*
    if has_dt {
        s = s.replace("Time.fixedDeltaTime", "dt");
        s = s.replace("Time.deltaTime", "dt");
    } else {
        s = s.replace("Time.fixedDeltaTime", "0.016_f32");
        s = s.replace("Time.deltaTime", "0.016_f32");
    }
    s = s.replace("Time.time", "ctx.elapsed_time()");

    // 4. Replace Mathf.*
    s = s.replace("Mathf.Sin(", "f32::sin(");
    s = s.replace("Mathf.Cos(", "f32::cos(");
    s = s.replace("Mathf.Tan(", "f32::tan(");
    s = s.replace("Mathf.Abs(", "f32::abs(");
    s = s.replace("Mathf.Sqrt(", "f32::sqrt(");
    s = s.replace("Mathf.Clamp(", "f32::clamp(");
    s = s.replace("Mathf.Min(", "f32::min(");
    s = s.replace("Mathf.Max(", "f32::max(");
    s = s.replace("Mathf.Lerp(", "lerp_f32(");
    s = s.replace("Mathf.PI", "std::f32::consts::PI");
    s = s.replace("Mathf.Deg2Rad", "(std::f32::consts::PI / 180.0_f32)");
    s = s.replace("Mathf.Rad2Deg", "(180.0_f32 / std::f32::consts::PI)");

    // 5. Replace Vector3 / Vector2 constants
    s = s.replace("Vector3.zero", "[0.0_f32, 0.0_f32, 0.0_f32]");
    s = s.replace("Vector3.one", "[1.0_f32, 1.0_f32, 1.0_f32]");
    s = s.replace("Vector3.up", "[0.0_f32, 1.0_f32, 0.0_f32]");
    s = s.replace("Vector3.down", "[0.0_f32, -1.0_f32, 0.0_f32]");
    s = s.replace("Vector3.left", "[-1.0_f32, 0.0_f32, 0.0_f32]");
    s = s.replace("Vector3.right", "[1.0_f32, 0.0_f32, 0.0_f32]");
    s = s.replace("Vector3.forward", "[0.0_f32, 0.0_f32, 1.0_f32]");
    s = s.replace("Vector3.back", "[0.0_f32, 0.0_f32, -1.0_f32]");
    s = s.replace("Vector2.zero", "[0.0_f32, 0.0_f32]");
    s = s.replace("Vector2.one", "[1.0_f32, 1.0_f32]");

    // 6. Replace `new Vector3(a, b, c)` / `new Vector2(a, b)` inline
    s = replace_inline_ctor(&s, "new Vector3");
    s = replace_inline_ctor(&s, "new Vector2");

    // 7. Normalize C# float literals (e.g. `5.0f` -> `5.0_f32`, `10f` -> `10.0_f32`)
    s = replace_float_suffixes(&s);

    // 8. Qualify struct fields with `self.` (unless shadowed by a local) and snake_case locals
    s = rewrite_identifiers(&s, field_map, locals);

    s
}

fn replace_input_key_call(src: &str, cs_prefix: &str, rust_fn: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    let needle = format!("{cs_prefix}(KeyCode.");
    while let Some(idx) = rest.find(&needle) {
        out.push_str(&rest[..idx]);
        let after = &rest[idx + needle.len()..];
        if let Some(close) = after.find(')') {
            let key = after[..close].trim();
            let _ = write!(out, "{rust_fn}(\"{key}\")");
            rest = &after[close + 1..];
        } else {
            out.push_str(&needle);
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

fn replace_inline_ctor(src: &str, ctor: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    let needle = format!("{ctor}(");
    while let Some(idx) = rest.find(&needle) {
        out.push_str(&rest[..idx]);
        let after = &rest[idx + needle.len()..];
        // Find matching ')'
        let mut depth = 1usize;
        let mut end = None;
        for (i, ch) in after.char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        if let Some(close) = end {
            let inner = &after[..close];
            let _ = write!(out, "[{inner}]");
            rest = &after[close + 1..];
        } else {
            out.push_str(&needle);
            rest = after;
        }
    }
    out.push_str(rest);
    out
}

fn replace_float_suffixes(src: &str) -> String {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len + 16);
    let mut i = 0;
    let mut in_string = false;

    while i < len {
        let b = bytes[i];
        if in_string {
            out.push(b as char);
            if b == b'\\' && i + 1 < len {
                i += 1;
                out.push(bytes[i] as char);
            } else if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_string = true;
            out.push('"');
            i += 1;
            continue;
        }

        // Check for numeric literal followed by `f` or `F`
        if b.is_ascii_digit() && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_')) {
            let start = i;
            let mut has_dot = false;
            while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                if bytes[i] == b'.' {
                    has_dot = true;
                }
                i += 1;
            }
            if i < len && (bytes[i] == b'f' || bytes[i] == b'F') {
                let next_ok = i + 1 == len || !(bytes[i + 1].is_ascii_alphanumeric() || bytes[i + 1] == b'_');
                if next_ok {
                    let num = &src[start..i];
                    if has_dot {
                        out.push_str(num);
                        out.push_str("_f32");
                    } else {
                        out.push_str(num);
                        out.push_str(".0_f32");
                    }
                    i += 1;
                    continue;
                }
            }
            out.push_str(&src[start..i]);
            continue;
        }

        out.push(b as char);
        i += 1;
    }
    out
}

fn rewrite_identifiers(
    src: &str,
    field_map: &HashMap<String, (String, String)>,
    locals: &HashMap<String, String>,
) -> String {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len + 16);
    let mut i = 0;
    let mut in_string = false;

    while i < len {
        let b = bytes[i];
        if in_string {
            out.push(b as char);
            if b == b'\\' && i + 1 < len {
                i += 1;
                out.push(bytes[i] as char);
            } else if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_string = true;
            out.push('"');
            i += 1;
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &src[start..i];
            let preceded_by_dot = start > 0 && bytes[start - 1] == b'.';
            let preceded_by_colon = start > 1 && bytes[start - 1] == b':' && bytes[start - 2] == b':';

            if !preceded_by_dot && !preceded_by_colon {
                if locals.contains_key(ident) {
                    out.push_str(&to_snake_case(ident));
                } else if let Some((rust_field, _)) = field_map.get(ident) {
                    out.push_str("self.");
                    out.push_str(rust_field);
                } else {
                    out.push_str(ident);
                }
            } else {
                out.push_str(ident);
            }
            continue;
        }
        out.push(b as char);
        i += 1;
    }
    out
}

// ============================================================================
// 2. Unreal Blueprint (T3D / JSON) -> Pure-Rust Transpiler
// ============================================================================

/// Direction of a Blueprint node pin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PinDirection {
    Input,
    Output,
}

/// A pin on an Unreal Blueprint `K2Node_*`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BpPin {
    pub pin_id: String,
    pub name: String,
    pub direction: PinDirection,
    pub category: String,
    pub default_value: Option<String>,
    /// Targets as `(target_node_name, target_pin_id)`.
    pub linked_to: Vec<(String, String)>,
}

/// Semantic kind of an Unreal Blueprint node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BpNodeKind {
    Event {
        event_name: String,
    },
    CallFunction {
        function_name: String,
        parent_class: Option<String>,
    },
    IfThenElse,
    VariableGet {
        var_name: String,
    },
    VariableSet {
        var_name: String,
    },
    Unknown {
        class_name: String,
    },
}

/// A single node in an Unreal Blueprint graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BpNode {
    pub name: String,
    pub class_name: String,
    pub kind: BpNodeKind,
    pub pins: Vec<BpPin>,
}

/// A parsed Unreal Blueprint graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BpGraph {
    pub name: String,
    /// Optional explicit variable declarations: `(name, rust_type, default_expr)`.
    pub variables: Vec<(String, String, Option<String>)>,
    pub nodes: Vec<BpNode>,
}

/// Parse an Unreal Blueprint T3D text snippet (`Begin Object Class=/Script/BlueprintGraph.K2Node_* ... End Object`).
pub fn parse_blueprint_t3d(t3d: &str) -> BpGraph {
    let mut graph_name = "BlueprintGraph".to_string();
    let mut nodes = Vec::new();
    let mut current: Option<BpNode> = None;

    for raw_line in t3d.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }

        if let Some(rest) = line.strip_prefix("Begin Object ") {
            let class_full = extract_t3d_attr(rest, "Class=").unwrap_or_default();
            let obj_name = extract_t3d_attr(rest, "Name=")
                .unwrap_or_else(|| format!("Node_{}", nodes.len()));

            // If this is an outer EdGraph wrapper, capture its name and continue.
            if class_full.contains("EdGraph") && !class_full.contains("K2Node") {
                graph_name = obj_name;
                continue;
            }

            let short_class = class_full
                .rsplit('.')
                .next()
                .unwrap_or(&class_full)
                .to_string();

            let kind = match short_class.as_str() {
                "K2Node_Event" => BpNodeKind::Event {
                    event_name: String::new(),
                },
                "K2Node_CallFunction" => BpNodeKind::CallFunction {
                    function_name: String::new(),
                    parent_class: None,
                },
                "K2Node_IfThenElse" => BpNodeKind::IfThenElse,
                "K2Node_VariableGet" => BpNodeKind::VariableGet {
                    var_name: String::new(),
                },
                "K2Node_VariableSet" => BpNodeKind::VariableSet {
                    var_name: String::new(),
                },
                _ => BpNodeKind::Unknown {
                    class_name: short_class.clone(),
                },
            };

            current = Some(BpNode {
                name: obj_name,
                class_name: short_class,
                kind,
                pins: Vec::new(),
            });
            continue;
        }

        if line == "End Object" {
            if let Some(node) = current.take() {
                nodes.push(node);
            }
            continue;
        }

        if let Some(node) = current.as_mut() {
            if line.starts_with("EventReference=") {
                if let Some(member) = extract_t3d_quoted_prop(line, "MemberName=") {
                    node.kind = BpNodeKind::Event { event_name: member };
                }
            } else if line.starts_with("FunctionReference=") {
                let member = extract_t3d_quoted_prop(line, "MemberName=").unwrap_or_default();
                let parent = extract_t3d_parent_class(line);
                node.kind = BpNodeKind::CallFunction {
                    function_name: member,
                    parent_class: parent,
                };
            } else if line.starts_with("VariableReference=") {
                if let Some(member) = extract_t3d_quoted_prop(line, "MemberName=") {
                    match &mut node.kind {
                        BpNodeKind::VariableGet { var_name } => *var_name = member,
                        BpNodeKind::VariableSet { var_name } => *var_name = member,
                        _ => {}
                    }
                }
            } else if let Some(pin_body) = line.strip_prefix("CustomProperties Pin ") {
                if let Some(pin) = parse_t3d_pin(pin_body) {
                    node.pins.push(pin);
                }
            }
        }
    }

    if let Some(node) = current.take() {
        nodes.push(node);
    }

    BpGraph {
        name: graph_name,
        variables: Vec::new(),
        nodes,
    }
}

/// Parse an Unreal Blueprint graph represented as a JSON document.
///
/// Expected schema:
/// ```json
/// {
///   "name": "BP_Spinner",
///   "variables": [{"name": "Speed", "type": "float", "default": "45.0"}],
///   "nodes": [
///     {
///       "name": "K2Node_Event_0",
///       "class": "K2Node_Event",
///       "event": "ReceiveTick",
///       "pins": [
///         {"id": "P1", "name": "then", "direction": "out", "category": "exec", "linked_to": [["K2Node_CallFunction_0", "P2"]]}
///       ]
///     }
///   ]
/// }
/// ```
pub fn parse_blueprint_json(json: &str) -> Result<BpGraph, String> {
    let root: Value = serde_json::from_str(json).map_err(|e| format!("Invalid Blueprint JSON: {e}"))?;

    let name = root
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("BlueprintGraph")
        .to_string();

    let mut variables = Vec::new();
    if let Some(vars) = root.get("variables").and_then(Value::as_array) {
        for v in vars {
            let vname = v.get("name").and_then(Value::as_str).unwrap_or("var").to_string();
            let vty = v.get("type").and_then(Value::as_str).unwrap_or("float");
            let rust_ty = map_bp_category_to_rust(vty).0.to_string();
            let def = v
                .get("default")
                .and_then(Value::as_str)
                .map(|d| format_bp_default_literal(vty, d));
            variables.push((vname, rust_ty, def));
        }
    }

    let mut nodes = Vec::new();
    if let Some(arr) = root.get("nodes").and_then(Value::as_array) {
        for (idx, n) in arr.iter().enumerate() {
            let nname = n
                .get("name")
                .and_then(Value::as_str)
                .map(String::from)
                .unwrap_or_else(|| format!("Node_{idx}"));
            let class_name = n
                .get("class")
                .and_then(Value::as_str)
                .unwrap_or("Unknown")
                .to_string();

            let kind = match class_name.as_str() {
                "K2Node_Event" => BpNodeKind::Event {
                    event_name: n
                        .get("event")
                        .and_then(Value::as_str)
                        .unwrap_or("ReceiveBeginPlay")
                        .to_string(),
                },
                "K2Node_CallFunction" => BpNodeKind::CallFunction {
                    function_name: n
                        .get("function")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    parent_class: n.get("parent").and_then(Value::as_str).map(String::from),
                },
                "K2Node_IfThenElse" => BpNodeKind::IfThenElse,
                "K2Node_VariableGet" => BpNodeKind::VariableGet {
                    var_name: n
                        .get("variable")
                        .and_then(Value::as_str)
                        .unwrap_or("var")
                        .to_string(),
                },
                "K2Node_VariableSet" => BpNodeKind::VariableSet {
                    var_name: n
                        .get("variable")
                        .and_then(Value::as_str)
                        .unwrap_or("var")
                        .to_string(),
                },
                _ => BpNodeKind::Unknown {
                    class_name: class_name.clone(),
                },
            };

            let mut pins = Vec::new();
            if let Some(parr) = n.get("pins").and_then(Value::as_array) {
                for p in parr {
                    let pin_id = p.get("id").and_then(Value::as_str).unwrap_or("").to_string();
                    let pname = p.get("name").and_then(Value::as_str).unwrap_or("").to_string();
                    let dir = match p.get("direction").and_then(Value::as_str).unwrap_or("in") {
                        "out" | "output" | "EGPD_Output" => PinDirection::Output,
                        _ => PinDirection::Input,
                    };
                    let category = p
                        .get("category")
                        .and_then(Value::as_str)
                        .unwrap_or("float")
                        .to_string();
                    let default_value = p.get("default").and_then(Value::as_str).map(String::from);
                    let mut linked_to = Vec::new();
                    if let Some(links) = p.get("linked_to").and_then(Value::as_array) {
                        for link in links {
                            if let Some(pair) = link.as_array() {
                                if pair.len() >= 2 {
                                    if let (Some(tn), Some(tp)) =
                                        (pair[0].as_str(), pair[1].as_str())
                                    {
                                        linked_to.push((tn.to_string(), tp.to_string()));
                                    }
                                }
                            }
                        }
                    }
                    pins.push(BpPin {
                        pin_id,
                        name: pname,
                        direction: dir,
                        category,
                        default_value,
                        linked_to,
                    });
                }
            }

            nodes.push(BpNode {
                name: nname,
                class_name,
                kind,
                pins,
            });
        }
    }

    Ok(BpGraph {
        name,
        variables,
        nodes,
    })
}

fn extract_t3d_attr(line: &str, key: &str) -> Option<String> {
    let idx = line.find(key)?;
    let rest = &line[idx + key.len()..];
    if let Some(quoted) = rest.strip_prefix('"') {
        let end = quoted.find('"')?;
        Some(quoted[..end].to_string())
    } else {
        let end = rest
            .find(|c: char| c.is_whitespace() || c == ',' || c == ')')
            .unwrap_or(rest.len());
        Some(rest[..end].to_string())
    }
}

fn extract_t3d_quoted_prop(line: &str, key: &str) -> Option<String> {
    let idx = line.find(key)?;
    let rest = &line[idx + key.len()..];
    if let Some(quoted) = rest.strip_prefix('"') {
        let end = quoted.find('"')?;
        Some(quoted[..end].to_string())
    } else {
        let end = rest
            .find(|c: char| c == ',' || c == ')' || c.is_whitespace())
            .unwrap_or(rest.len());
        Some(rest[..end].trim_matches('"').to_string())
    }
}

fn extract_t3d_parent_class(line: &str) -> Option<String> {
    let idx = line.find("MemberParent=")?;
    let rest = &line[idx + "MemberParent=".len()..];
    let end = rest.find(',').unwrap_or(rest.len());
    let raw = rest[..end].trim();
    if raw.is_empty() {
        None
    } else {
        Some(raw.to_string())
    }
}

fn parse_t3d_pin(pin_body: &str) -> Option<BpPin> {
    let inner = pin_body.trim().strip_prefix('(')?.strip_suffix(')')?;
    let pin_id = extract_t3d_prop_value(inner, "PinId=").unwrap_or_default();
    let name = extract_t3d_prop_value(inner, "PinName=").unwrap_or_default();
    let dir_str = extract_t3d_prop_value(inner, "Direction=").unwrap_or_default();
    let direction = if dir_str.contains("Output") {
        PinDirection::Output
    } else {
        PinDirection::Input
    };
    let category = extract_t3d_prop_value(inner, "PinType.PinCategory=").unwrap_or_default();
    let default_value = extract_t3d_prop_value(inner, "DefaultValue=");
    let linked_to = parse_t3d_linked_to(inner);

    Some(BpPin {
        pin_id,
        name,
        direction,
        category,
        default_value,
        linked_to,
    })
}

fn extract_t3d_prop_value(s: &str, key: &str) -> Option<String> {
    let idx = s.find(key)?;
    let rest = &s[idx + key.len()..];
    if let Some(quoted) = rest.strip_prefix('"') {
        let mut out = String::new();
        let mut chars = quoted.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                if let Some(next) = chars.next() {
                    out.push(next);
                }
            } else if c == '"' {
                break;
            } else {
                out.push(c);
            }
        }
        Some(out)
    } else {
        let end = rest.find([',', ')']).unwrap_or(rest.len());
        Some(rest[..end].trim().to_string())
    }
}

fn parse_t3d_linked_to(s: &str) -> Vec<(String, String)> {
    let mut links = Vec::new();
    let Some(idx) = s.find("LinkedTo=(") else {
        return links;
    };
    let rest = &s[idx + "LinkedTo=(".len()..];
    let Some(end) = rest.find(')') else {
        return links;
    };
    let inside = &rest[..end];
    for entry in inside.split(',') {
        let parts: Vec<&str> = entry.split_whitespace().collect();
        if parts.len() >= 2 {
            links.push((parts[0].to_string(), parts[1].to_string()));
        }
    }
    links
}

fn map_bp_category_to_rust(cat: &str) -> (&'static str, &'static str) {
    match cat.trim().to_ascii_lowercase().as_str() {
        "float" | "real" | "double" => ("f32", "0.0_f32"),
        "int" | "int64" | "byte" => ("i32", "0"),
        "bool" => ("bool", "false"),
        "string" | "text" | "name" => ("String", "String::new()"),
        "struct" | "vector" | "rotator" => ("[f32; 3]", "[0.0_f32; 3]"),
        _ => ("f32", "0.0_f32"),
    }
}

fn format_bp_default_literal(cat: &str, raw: &str) -> String {
    let v = raw.trim();
    match cat.trim().to_ascii_lowercase().as_str() {
        "bool" => {
            if v.eq_ignore_ascii_case("true") || v == "1" {
                "true".to_string()
            } else {
                "false".to_string()
            }
        }
        "int" | "int64" | "byte" => v.parse::<i32>().map(|n| n.to_string()).unwrap_or_else(|_| "0".to_string()),
        "string" | "text" | "name" => format!("\"{}\".to_string()", v.replace('"', "\\\"")),
        "struct" | "vector" | "rotator" => parse_bp_vec3_default(v),
        _ => normalize_cs_float_literal(v),
    }
}

fn parse_bp_vec3_default(raw: &str) -> String {
    let trimmed = raw.trim();
    // Handle Unreal `(X=1.0,Y=2.0,Z=3.0)` or `(Pitch=0,Yaw=90,Roll=0)`
    if trimmed.starts_with('(') && trimmed.ends_with(')') {
        let inner = &trimmed[1..trimmed.len() - 1];
        let mut vals = [0.0_f32; 3];
        for (idx, part) in inner.split(',').enumerate().take(3) {
            let num_str = part.split('=').next_back().unwrap_or("0").trim();
            vals[idx] = num_str.parse::<f32>().unwrap_or(0.0);
        }
        return format!("[{:?}_f32, {:?}_f32, {:?}_f32]", vals[0], vals[1], vals[2]);
    }
    // Handle comma-separated `"0.0, 90.0, 0.0"`
    let parts: Vec<&str> = trimmed.split(',').collect();
    if parts.len() == 3 {
        let x = normalize_cs_float_literal(parts[0]);
        let y = normalize_cs_float_literal(parts[1]);
        let z = normalize_cs_float_literal(parts[2]);
        return format!("[{x}, {y}, {z}]");
    }
    "[0.0_f32, 0.0_f32, 0.0_f32]".to_string()
}

/// Transpile a parsed Unreal Blueprint graph into a pure-Rust module targeting `PolymourHost`.
pub fn transpile_unreal_blueprint(graph: &BpGraph) -> TranspiledRustModule {
    let struct_name = sanitize_pascal_ident(&graph.name);
    let module_name = to_snake_case(&struct_name);

    // Index nodes by name.
    let node_map: HashMap<&str, &BpNode> =
        graph.nodes.iter().map(|n| (n.name.as_str(), n)).collect();

    // Collect variables from explicit declarations + VariableGet / VariableSet nodes.
    let mut var_types: HashMap<String, (String, String)> = HashMap::new(); // rust_name -> (rust_ty, default)
    for (vname, rty, def) in &graph.variables {
        let rname = to_snake_case(vname);
        let default_expr = def
            .clone()
            .unwrap_or_else(|| match rty.as_str() {
                "bool" => "false".to_string(),
                "i32" => "0".to_string(),
                "String" => "String::new()".to_string(),
                "[f32; 3]" => "[0.0_f32; 3]".to_string(),
                _ => "0.0_f32".to_string(),
            });
        var_types.insert(rname, (rty.clone(), default_expr));
    }
    for node in &graph.nodes {
        match &node.kind {
            BpNodeKind::VariableGet { var_name } | BpNodeKind::VariableSet { var_name } => {
                if !var_name.is_empty() {
                    let rname = to_snake_case(var_name);
                    var_types.entry(rname).or_insert_with(|| {
                        let cat = node
                            .pins
                            .iter()
                            .find(|p| p.category != "exec" && p.name != "self")
                            .map(|p| p.category.as_str())
                            .unwrap_or("float");
                        let (rty, def) = map_bp_category_to_rust(cat);
                        (rty.to_string(), def.to_string())
                    });
                }
            }
            _ => {}
        }
    }

    let mut sorted_vars: Vec<(String, String, String)> = var_types
        .into_iter()
        .map(|(k, (t, d))| (k, t, d))
        .collect();
    sorted_vars.sort_by(|a, b| a.0.cmp(&b.0));

    let mut translated_lines = 0usize;
    let mut todo_lines = 0usize;
    let mut todos = Vec::new();

    let mut out = String::new();
    let _ = writeln!(out, "//! Auto-transpiled from Unreal Blueprint `{}`.", graph.name);
    let _ = writeln!(out, "#![allow(unused_variables, unused_mut, dead_code)]");
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "use crate::host::{{MigratedBehaviour, PolymourHost, vec3_add, vec3_scale, vec3_sub}};"
    );
    let _ = writeln!(out);

    // Struct definition
    let _ = writeln!(out, "#[derive(Debug, Clone)]");
    let _ = writeln!(out, "pub struct {struct_name} {{");
    let _ = writeln!(out, "    pub entity: String,");
    for (vname, vty, _) in &sorted_vars {
        let _ = writeln!(out, "    pub {vname}: {vty},");
    }
    let _ = writeln!(out, "}}");
    let _ = writeln!(out);

    // Default implementation
    let _ = writeln!(out, "impl Default for {struct_name} {{");
    let _ = writeln!(out, "    fn default() -> Self {{");
    let _ = writeln!(out, "        Self {{");
    let _ = writeln!(out, "            entity: \"{struct_name}\".to_string(),");
    for (vname, _, vdef) in &sorted_vars {
        let _ = writeln!(out, "            {vname}: {vdef},");
    }
    let _ = writeln!(out, "        }}");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "}}");
    let _ = writeln!(out);

    let begin_play_node = graph.nodes.iter().find(|n| {
        matches!(
            &n.kind,
            BpNodeKind::Event { event_name } if event_name == "ReceiveBeginPlay"
        )
    });
    let tick_node = graph.nodes.iter().find(|n| {
        matches!(
            &n.kind,
            BpNodeKind::Event { event_name } if event_name == "ReceiveTick"
        )
    });

    let _ = writeln!(out, "impl {struct_name} {{");

    // on_begin_play
    let _ = writeln!(
        out,
        "    pub fn on_begin_play(&mut self, ctx: &mut dyn PolymourHost) {{"
    );
    if let Some(ev) = begin_play_node {
        let mut visited = HashSet::new();
        visited.insert(ev.name.clone());
        if let Some(next_name) = find_next_exec_node(ev, "then") {
            emit_bp_exec_chain(
                next_name,
                &node_map,
                2,
                &mut visited,
                &mut out,
                &mut translated_lines,
                &mut todo_lines,
                &mut todos,
            );
        }
    }
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out);

    // on_tick
    let _ = writeln!(
        out,
        "    pub fn on_tick(&mut self, ctx: &mut dyn PolymourHost, dt: f32) {{"
    );
    if let Some(ev) = tick_node {
        let mut visited = HashSet::new();
        visited.insert(ev.name.clone());
        if let Some(next_name) = find_next_exec_node(ev, "then") {
            emit_bp_exec_chain(
                next_name,
                &node_map,
                2,
                &mut visited,
                &mut out,
                &mut translated_lines,
                &mut todo_lines,
                &mut todos,
            );
        }
    }
    let _ = writeln!(out, "    }}");

    // Any other custom events
    for ev in &graph.nodes {
        if let BpNodeKind::Event { event_name } = &ev.kind {
            if event_name != "ReceiveBeginPlay" && event_name != "ReceiveTick" && !event_name.is_empty() {
                let fn_name = format!("on_{}", to_snake_case(event_name));
                let _ = writeln!(out);
                let _ = writeln!(
                    out,
                    "    pub fn {fn_name}(&mut self, ctx: &mut dyn PolymourHost) {{"
                );
                let mut visited = HashSet::new();
                visited.insert(ev.name.clone());
                if let Some(next_name) = find_next_exec_node(ev, "then") {
                    emit_bp_exec_chain(
                        next_name,
                        &node_map,
                        2,
                        &mut visited,
                        &mut out,
                        &mut translated_lines,
                        &mut todo_lines,
                        &mut todos,
                    );
                }
                let _ = writeln!(out, "    }}");
            }
        }
    }

    let _ = writeln!(out, "}}");
    let _ = writeln!(out);

    // MigratedBehaviour trait impl
    let _ = writeln!(out, "impl MigratedBehaviour for {struct_name} {{");
    let _ = writeln!(out, "    fn entity_name(&self) -> &str {{");
    let _ = writeln!(out, "        &self.entity");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "    fn start(&mut self, ctx: &mut dyn PolymourHost) {{");
    let _ = writeln!(out, "        {struct_name}::on_begin_play(self, ctx);");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "    fn update(&mut self, ctx: &mut dyn PolymourHost, dt: f32) {{");
    let _ = writeln!(out, "        {struct_name}::on_tick(self, ctx, dt);");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "}}");

    TranspiledRustModule {
        module_name,
        struct_name,
        source_path: format!("{}.t3d", graph.name),
        source_kind: SourceKind::UnrealBlueprint,
        rust_code: out,
        translated_lines,
        todo_lines,
        todos,
    }
}

fn find_next_exec_node<'a>(node: &'a BpNode, preferred_pin: &str) -> Option<&'a str> {
    // Prefer exact pin name match (case-insensitive)
    if let Some(pin) = node.pins.iter().find(|p| {
        p.direction == PinDirection::Output
            && p.category == "exec"
            && p.name.eq_ignore_ascii_case(preferred_pin)
    }) {
        if let Some((target, _)) = pin.linked_to.first() {
            return Some(target.as_str());
        }
    }
    // Fallback: if preferred is "then", accept "True" or first output exec pin
    if preferred_pin.eq_ignore_ascii_case("then") {
        if let Some(pin) = node
            .pins
            .iter()
            .find(|p| p.direction == PinDirection::Output && p.category == "exec")
        {
            if let Some((target, _)) = pin.linked_to.first() {
                return Some(target.as_str());
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn emit_bp_exec_chain(
    start_node: &str,
    node_map: &HashMap<&str, &BpNode>,
    indent: usize,
    visited: &mut HashSet<String>,
    out: &mut String,
    translated_lines: &mut usize,
    todo_lines: &mut usize,
    todos: &mut Vec<String>,
) {
    let mut current = Some(start_node);
    while let Some(name) = current {
        if !visited.insert(name.to_string()) {
            break;
        }
        let Some(node) = node_map.get(name).copied() else {
            break;
        };
        let pad = "    ".repeat(indent);

        match &node.kind {
            BpNodeKind::CallFunction { function_name, .. } => {
                match function_name.as_str() {
                    "PrintString" => {
                        let msg = resolve_bp_input(node, "InString", node_map, "\"\".to_string()");
                        let _ = writeln!(out, "{pad}eprintln!(\"{{}}\", {msg});");
                        *translated_lines += 1;
                    }
                    "K2_SetActorLocation" => {
                        let loc = resolve_bp_input(
                            node,
                            "NewLocation",
                            node_map,
                            "[0.0_f32, 0.0_f32, 0.0_f32]",
                        );
                        let _ = writeln!(out, "{pad}ctx.set_object_position(&self.entity, {loc});");
                        *translated_lines += 1;
                    }
                    "K2_AddActorLocalOffset" | "K2_AddActorWorldOffset" => {
                        let delta = resolve_bp_input(
                            node,
                            "DeltaLocation",
                            node_map,
                            "[0.0_f32, 0.0_f32, 0.0_f32]",
                        );
                        let _ = writeln!(out, "{pad}ctx.translate_object(&self.entity, {delta});");
                        *translated_lines += 1;
                    }
                    "K2_AddActorLocalRotation" | "K2_AddActorWorldRotation" => {
                        let rot = resolve_bp_input(
                            node,
                            "DeltaRotation",
                            node_map,
                            "[0.0_f32, 0.0_f32, 0.0_f32]",
                        );
                        let _ = writeln!(out, "{pad}ctx.rotate_object_deg(&self.entity, {rot});");
                        *translated_lines += 1;
                    }
                    "K2_SetActorRotation" => {
                        let rot = resolve_bp_input(
                            node,
                            "NewRotation",
                            node_map,
                            "[0.0_f32, 0.0_f32, 0.0_f32]",
                        );
                        let _ = writeln!(
                            out,
                            "{pad}ctx.set_object_rotation_deg(&self.entity, {rot});"
                        );
                        *translated_lines += 1;
                    }
                    other => {
                        let msg = format!("Unreal Blueprint call `{other}` (node `{}`)", node.name);
                        let _ = writeln!(out, "{pad}// TODO(migrate): {msg}");
                        *todo_lines += 1;
                        todos.push(msg);
                    }
                }
                current = find_next_exec_node(node, "then");
            }
            BpNodeKind::IfThenElse => {
                let cond = resolve_bp_input(node, "Condition", node_map, "false");
                let _ = writeln!(out, "{pad}if {cond} {{");
                *translated_lines += 1;
                if let Some(then_target) = find_next_exec_node(node, "then")
                    .or_else(|| find_next_exec_node(node, "True"))
                {
                    let mut branch_visited = visited.clone();
                    emit_bp_exec_chain(
                        then_target,
                        node_map,
                        indent + 1,
                        &mut branch_visited,
                        out,
                        translated_lines,
                        todo_lines,
                        todos,
                    );
                }
                let else_target = find_next_exec_node(node, "else")
                    .or_else(|| find_next_exec_node(node, "False"));
                if let Some(else_node) = else_target {
                    let _ = writeln!(out, "{pad}}} else {{");
                    let mut branch_visited = visited.clone();
                    emit_bp_exec_chain(
                        else_node,
                        node_map,
                        indent + 1,
                        &mut branch_visited,
                        out,
                        translated_lines,
                        todo_lines,
                        todos,
                    );
                }
                let _ = writeln!(out, "{pad}}}");
                break;
            }
            BpNodeKind::VariableSet { var_name } => {
                let rname = to_snake_case(var_name);
                let val_pin = node
                    .pins
                    .iter()
                    .find(|p| p.direction == PinDirection::Input && p.category != "exec" && p.name != "self");
                let val_expr = match val_pin {
                    Some(pin) => resolve_bp_pin_expr(pin, node_map, 0),
                    None => "Default::default()".to_string(),
                };
                let _ = writeln!(out, "{pad}self.{rname} = {val_expr};");
                *translated_lines += 1;
                current = find_next_exec_node(node, "then");
            }
            BpNodeKind::Event { .. } | BpNodeKind::VariableGet { .. } => {
                current = find_next_exec_node(node, "then");
            }
            BpNodeKind::Unknown { class_name } => {
                let msg = format!("Unreal Blueprint node `{class_name}` (`{}`)", node.name);
                let _ = writeln!(out, "{pad}// TODO(migrate): {msg}");
                *todo_lines += 1;
                todos.push(msg);
                current = find_next_exec_node(node, "then");
            }
        }
    }
}

fn resolve_bp_input(
    node: &BpNode,
    pin_name: &str,
    node_map: &HashMap<&str, &BpNode>,
    fallback: &str,
) -> String {
    if let Some(pin) = node
        .pins
        .iter()
        .find(|p| p.direction == PinDirection::Input && p.name.eq_ignore_ascii_case(pin_name))
    {
        return resolve_bp_pin_expr(pin, node_map, 0);
    }
    fallback.to_string()
}

fn resolve_bp_pin_expr(pin: &BpPin, node_map: &HashMap<&str, &BpNode>, depth: usize) -> String {
    if depth > 16 {
        return "Default::default()".to_string();
    }
    if let Some((src_node_name, src_pin_id)) = pin.linked_to.first() {
        if let Some(src_node) = node_map.get(src_node_name.as_str()).copied() {
            // Check if linked to ReceiveTick's DeltaSeconds output
            if let BpNodeKind::Event { event_name } = &src_node.kind {
                if event_name == "ReceiveTick" {
                    if let Some(src_pin) = src_node.pins.iter().find(|p| p.pin_id == *src_pin_id) {
                        if src_pin.name.eq_ignore_ascii_case("DeltaSeconds") {
                            return "dt".to_string();
                        }
                    }
                }
            }
            return eval_bp_pure_node(src_node, node_map, depth + 1);
        }
    }

    if let Some(def) = &pin.default_value {
        return format_bp_default_literal(&pin.category, def);
    }

    map_bp_category_to_rust(&pin.category).1.to_string()
}

fn eval_bp_pure_node(node: &BpNode, node_map: &HashMap<&str, &BpNode>, depth: usize) -> String {
    match &node.kind {
        BpNodeKind::VariableGet { var_name } => format!("self.{}", to_snake_case(var_name)),
        BpNodeKind::CallFunction { function_name, .. } => {
            let mut data_inputs = node
                .pins
                .iter()
                .filter(|p| p.direction == PinDirection::Input && p.category != "exec" && p.name != "self");
            let a = data_inputs
                .next()
                .map(|p| resolve_bp_pin_expr(p, node_map, depth))
                .unwrap_or_else(|| "0.0_f32".to_string());
            let b = data_inputs
                .next()
                .map(|p| resolve_bp_pin_expr(p, node_map, depth))
                .unwrap_or_else(|| "0.0_f32".to_string());

            match function_name.as_str() {
                "Multiply_FloatFloat" | "Multiply_DoubleDouble" => format!("({a} * {b})"),
                "Add_FloatFloat" | "Add_DoubleDouble" => format!("({a} + {b})"),
                "Subtract_FloatFloat" | "Subtract_DoubleDouble" => format!("({a} - {b})"),
                "Divide_FloatFloat" | "Divide_DoubleDouble" => format!("({a} / {b})"),
                "Add_VectorVector" => format!("vec3_add({a}, {b})"),
                "Subtract_VectorVector" => format!("vec3_sub({a}, {b})"),
                "Multiply_VectorFloat" => format!("vec3_scale({a}, {b})"),
                "Greater_FloatFloat" | "Greater_DoubleDouble" => format!("({a} > {b})"),
                "Less_FloatFloat" | "Less_DoubleDouble" => format!("({a} < {b})"),
                "EqualEqual_BoolBool" | "EqualEqual_FloatFloat" => format!("({a} == {b})"),
                "Not_PreBool" => format!("(!{a})"),
                "Sin" => format!("f32::sin({a})"),
                "Cos" => format!("f32::cos({a})"),
                "MakeVector" | "MakeRotator" => {
                    let c = data_inputs
                        .next()
                        .map(|p| resolve_bp_pin_expr(p, node_map, depth))
                        .unwrap_or_else(|| "0.0_f32".to_string());
                    format!("[{a}, {b}, {c}]")
                }
                _ => "Default::default()".to_string(),
            }
        }
        _ => "Default::default()".to_string(),
    }
}

// ============================================================================
// 3. Standalone Rust Crate & MIGRATION_REPORT.md Generator
// ============================================================================

/// Summary row for a single converted asset (mesh, material, scene, script, etc.).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetConversionEntry {
    pub source_path: String,
    pub target_path: String,
    pub kind: String,
    pub status: String,
    pub notes: String,
}

/// Overall metadata for generating `MIGRATION_REPORT.md`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MigrationSummary {
    pub source_engine: String,
    pub source_project: String,
    pub assets: Vec<AssetConversionEntry>,
    pub notes: Vec<String>,
}

/// Generate a standalone compilable Rust crate at `<out_dir>/rust_logic/`
/// and a detailed `<out_dir>/MIGRATION_REPORT.md`.
pub fn write_migrated_rust_project(
    out_dir: &Path,
    project_name: &str,
    modules: &[TranspiledRustModule],
    summary: &MigrationSummary,
) -> io::Result<()> {
    let crate_dir = out_dir.join("rust_logic");
    let src_dir = crate_dir.join("src");
    fs::create_dir_all(&src_dir)?;

    let pkg_name = sanitize_crate_name(project_name);

    // 1. Cargo.toml
    let cargo_toml = format!(
        "[package]\nname = \"{pkg_name}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\n"
    );
    fs::write(crate_dir.join("Cargo.toml"), cargo_toml)?;

    // 2. src/host.rs
    fs::write(src_dir.join("host.rs"), HOST_RS_TEMPLATE)?;

    // 3. src/<module>.rs (deduplicate module names if collisions occur)
    let mut used_names: HashSet<String> = HashSet::new();
    let mut registered: Vec<(String, String)> = Vec::new(); // (module_name, struct_name)

    for m in modules {
        let mut mod_name = if m.module_name.is_empty() {
            "migrated_script".to_string()
        } else {
            m.module_name.clone()
        };
        if used_names.contains(&mod_name) {
            let mut suffix = 2usize;
            while used_names.contains(&format!("{mod_name}_{suffix}")) {
                suffix += 1;
            }
            mod_name = format!("{mod_name}_{suffix}");
        }
        used_names.insert(mod_name.clone());

        fs::write(src_dir.join(format!("{mod_name}.rs")), &m.rust_code)?;
        registered.push((mod_name, m.struct_name.clone()));
    }

    // 4. src/lib.rs
    let mut lib_rs = String::new();
    let _ = writeln!(lib_rs, "//! Auto-generated Polymour pure-Rust logic crate for `{project_name}`.");
    let _ = writeln!(lib_rs);
    let _ = writeln!(lib_rs, "pub mod host;");
    for (mod_name, _) in &registered {
        let _ = writeln!(lib_rs, "pub mod {mod_name};");
    }
    let _ = writeln!(lib_rs);
    let _ = writeln!(lib_rs, "pub use host::{{MigratedBehaviour, PolymourHost}};");
    let _ = writeln!(lib_rs);
    let _ = writeln!(
        lib_rs,
        "/// Instantiate and return every transpiled behaviour module in this project."
    );
    let _ = writeln!(
        lib_rs,
        "pub fn register_all() -> Vec<Box<dyn MigratedBehaviour>> {{"
    );
    let _ = writeln!(lib_rs, "    vec![");
    for (mod_name, struct_name) in &registered {
        let _ = writeln!(
            lib_rs,
            "        Box::new({mod_name}::{struct_name}::default()),"
        );
    }
    let _ = writeln!(lib_rs, "    ]");
    let _ = writeln!(lib_rs, "}}");
    fs::write(src_dir.join("lib.rs"), lib_rs)?;

    // 5. MIGRATION_REPORT.md
    let report = render_migration_report(project_name, modules, summary);
    fs::write(out_dir.join("MIGRATION_REPORT.md"), report)?;

    Ok(())
}

fn render_migration_report(
    project_name: &str,
    modules: &[TranspiledRustModule],
    summary: &MigrationSummary,
) -> String {
    let total_translated: usize = modules.iter().map(|m| m.translated_lines).sum();
    let total_todos: usize = modules.iter().map(|m| m.todo_lines).sum();
    let total_lines = total_translated + total_todos;
    let overall_pct = if total_lines == 0 {
        100.0
    } else {
        (total_translated as f32 / total_lines as f32) * 100.0
    };

    let mut md = String::new();
    let _ = writeln!(md, "# Migration Report: {project_name}");
    let _ = writeln!(md);
    let _ = writeln!(
        md,
        "- **Source Engine:** {}",
        if summary.source_engine.is_empty() {
            "Unknown"
        } else {
            &summary.source_engine
        }
    );
    if !summary.source_project.is_empty() {
        let _ = writeln!(md, "- **Source Project:** `{}`", summary.source_project);
    }
    let _ = writeln!(md, "- **Converted Assets:** {}", summary.assets.len());
    let _ = writeln!(md, "- **Transpiled Logic Modules:** {}", modules.len());
    let _ = writeln!(
        md,
        "- **Overall Logic Translation Coverage:** {:.1}% ({total_translated}/{total_lines} lines)",
        overall_pct
    );
    let _ = writeln!(md);

    // Assets table
    let _ = writeln!(md, "## Converted Assets");
    let _ = writeln!(md);
    if summary.assets.is_empty() {
        let _ = writeln!(md, "_No non-script assets recorded._");
    } else {
        let _ = writeln!(md, "| Source | Target | Kind | Status | Notes |");
        let _ = writeln!(md, "| --- | --- | --- | --- | --- |");
        for a in &summary.assets {
            let _ = writeln!(
                md,
                "| `{}` | `{}` | {} | {} | {} |",
                a.source_path, a.target_path, a.kind, a.status, a.notes
            );
        }
    }
    let _ = writeln!(md);

    // Scripts / Blueprints table
    let _ = writeln!(md, "## Logic Transpilation Coverage");
    let _ = writeln!(md);
    if modules.is_empty() {
        let _ = writeln!(md, "_No scripts or Blueprints transpiled._");
    } else {
        let _ = writeln!(
            md,
            "| Module | Source | Kind | Translated | TODOs | Coverage |"
        );
        let _ = writeln!(md, "| --- | --- | --- | ---: | ---: | ---: |");
        for m in modules {
            let _ = writeln!(
                md,
                "| `src/{}.rs` | `{}` | {} | {} | {} | {:.1}% |",
                m.module_name,
                m.source_path,
                m.source_kind.as_str(),
                m.translated_lines,
                m.todo_lines,
                m.coverage_percent()
            );
        }
    }
    let _ = writeln!(md);

    // Itemized TODOs
    let _ = writeln!(md, "## Itemized TODOs");
    let _ = writeln!(md);
    let mut any_todo = false;
    for m in modules {
        if m.todos.is_empty() {
            continue;
        }
        any_todo = true;
        let _ = writeln!(md, "### `{}` (`src/{}.rs`)", m.struct_name, m.module_name);
        for todo in &m.todos {
            let _ = writeln!(md, "- [ ] `{todo}`");
        }
        let _ = writeln!(md);
    }
    if !any_todo {
        let _ = writeln!(md, "_No remaining `TODO(migrate)` items._");
        let _ = writeln!(md);
    }

    if !summary.notes.is_empty() {
        let _ = writeln!(md, "## Additional Notes");
        let _ = writeln!(md);
        for note in &summary.notes {
            let _ = writeln!(md, "- {note}");
        }
    }

    md
}

const HOST_RS_TEMPLATE: &str = r#"//! Minimal Polymour host interface for standalone migrated logic crates.

/// Runtime host callbacks implemented by Polymour / `polymour-sdk`.
pub trait PolymourHost {
    fn translate_object(&mut self, entity: &str, delta: [f32; 3]);
    fn rotate_object_deg(&mut self, entity: &str, euler_deg: [f32; 3]);
    fn set_object_position(&mut self, entity: &str, pos: [f32; 3]);
    fn set_object_rotation_deg(&mut self, entity: &str, euler_deg: [f32; 3]);
    fn key_down(&self, key: &str) -> bool;
    fn key_pressed(&self, key: &str) -> bool;
    fn key_released(&self, key: &str) -> bool;
    fn axis(&self, name: &str) -> f32;
    fn elapsed_time(&self) -> f32;
}

/// Common lifecycle interface implemented by all transpiled scripts and Blueprints.
pub trait MigratedBehaviour {
    fn entity_name(&self) -> &str;
    fn start(&mut self, ctx: &mut dyn PolymourHost) {
        let _ = ctx;
    }
    fn update(&mut self, ctx: &mut dyn PolymourHost, dt: f32) {
        let _ = (ctx, dt);
    }
    fn fixed_update(&mut self, ctx: &mut dyn PolymourHost, dt: f32) {
        let _ = (ctx, dt);
    }
}

#[inline]
pub fn vec3_add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn vec3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn vec3_scale(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
pub fn vec2_add(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline]
pub fn vec2_scale(v: [f32; 2], s: f32) -> [f32; 2] {
    [v[0] * s, v[1] * s]
}

#[inline]
pub fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
"#;

// ============================================================================
// Identifier Helpers
// ============================================================================

fn to_snake_case(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    let chars: Vec<char> = s.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        if c.is_alphanumeric() {
            if c.is_uppercase() {
                if i > 0 {
                    let prev = chars[i - 1];
                    let next_is_lower = chars.get(i + 1).is_some_and(|n| n.is_lowercase());
                    if prev.is_lowercase() || (prev.is_uppercase() && next_is_lower) || prev.is_ascii_digit() {
                        if !out.ends_with('_') {
                            out.push('_');
                        }
                    }
                }
                for lc in c.to_lowercase() {
                    out.push(lc);
                }
            } else {
                out.push(c);
            }
        } else if !out.is_empty() && !out.ends_with('_') {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        return "unnamed".to_string();
    }
    if trimmed.as_bytes()[0].is_ascii_digit() {
        return format!("n_{trimmed}");
    }
    if is_rust_keyword(&trimmed) {
        return format!("{trimmed}_val");
    }
    trimmed
}

fn sanitize_pascal_ident(s: &str) -> String {
    let mut out = String::new();
    let mut cap_next = true;
    for c in s.chars() {
        if c.is_alphanumeric() {
            if cap_next {
                for uc in c.to_uppercase() {
                    out.push(uc);
                }
                cap_next = false;
            } else {
                out.push(c);
            }
        } else {
            cap_next = true;
        }
    }
    if out.is_empty() {
        "MigratedBehaviour".to_string()
    } else if out.as_bytes()[0].is_ascii_digit() {
        format!("Script{out}")
    } else {
        out
    }
}

fn stem_pascal(filename: &str) -> String {
    let stem = Path::new(filename)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("MigratedScript");
    sanitize_pascal_ident(stem)
}

fn sanitize_crate_name(name: &str) -> String {
    let mut out = String::new();
    for c in name.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
        } else if (c == '-' || c == '_' || c == ' ') && !out.ends_with('-') && !out.is_empty() {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() || trimmed.as_bytes()[0].is_ascii_digit() {
        format!("polymour-{trimmed}")
    } else {
        trimmed
    }
}

fn is_rust_keyword(s: &str) -> bool {
    matches!(
        s,
        "as" | "break"
            | "const"
            | "continue"
            | "crate"
            | "else"
            | "enum"
            | "extern"
            | "false"
            | "fn"
            | "for"
            | "if"
            | "impl"
            | "in"
            | "let"
            | "loop"
            | "match"
            | "mod"
            | "move"
            | "mut"
            | "pub"
            | "ref"
            | "return"
            | "self"
            | "Self"
            | "static"
            | "struct"
            | "super"
            | "trait"
            | "true"
            | "type"
            | "unsafe"
            | "use"
            | "where"
            | "while"
            | "async"
            | "await"
            | "dyn"
    )
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const UNITY_SAMPLE: &str = r#"
using UnityEngine;

namespace Demo.Gameplay {
    // Rotates and moves an entity with WASD input.
    public class RotatorAndMover : MonoBehaviour {
        [SerializeField] private float speed = 5.0f;
        [SerializeField] private float turnSpeed = 90.0f;
        public Vector3 moveDir = new Vector3(0.0f, 0.0f, 1.0f);
        public bool active = true;
        public GameObject target;

        void Start() {
            Debug.Log("RotatorAndMover initialized");
        }

        void Update() {
            if (Input.GetKey(KeyCode.W)) {
                transform.Translate(moveDir * speed * Time.deltaTime);
            }
            float h = Input.GetAxis("Horizontal");
            float yaw = Mathf.Clamp(h, -1.0f, 1.0f) * turnSpeed * Time.deltaTime;
            transform.Rotate(0.0f, yaw, 0.0f);
            /* Unrecognized Unity API should become a structured TODO */
            GetComponent<Rigidbody>().AddForce(Vector3.up);
        }
    }
}
"#;

    const UNREAL_T3D_SAMPLE: &str = r#"
Begin Object Class=/Script/Engine.EdGraph Name="EventGraph"
Begin Object Class=/Script/BlueprintGraph.K2Node_Event Name="K2Node_Event_0"
   EventReference=(MemberParent=Class'"/Script/Engine.Actor"',MemberName="ReceiveBeginPlay")
   CustomProperties Pin (PinId=A1,PinName="then",Direction="EGPD_Output",PinType.PinCategory="exec",LinkedTo=(K2Node_CallFunction_0 B1,),)
End Object
Begin Object Class=/Script/BlueprintGraph.K2Node_CallFunction Name="K2Node_CallFunction_0"
   FunctionReference=(MemberParent=Class'"/Script/Engine.KismetSystemLibrary"',MemberName="PrintString")
   CustomProperties Pin (PinId=B1,PinName="execute",PinType.PinCategory="exec",LinkedTo=(K2Node_Event_0 A1,),)
   CustomProperties Pin (PinId=B2,PinName="then",Direction="EGPD_Output",PinType.PinCategory="exec",)
   CustomProperties Pin (PinId=B3,PinName="InString",PinType.PinCategory="string",DefaultValue="Blueprint Started",)
End Object
Begin Object Class=/Script/BlueprintGraph.K2Node_Event Name="K2Node_Event_1"
   EventReference=(MemberParent=Class'"/Script/Engine.Actor"',MemberName="ReceiveTick")
   CustomProperties Pin (PinId=C1,PinName="then",Direction="EGPD_Output",PinType.PinCategory="exec",LinkedTo=(K2Node_IfThenElse_0 D1,),)
   CustomProperties Pin (PinId=C2,PinName="DeltaSeconds",Direction="EGPD_Output",PinType.PinCategory="real",)
End Object
Begin Object Class=/Script/BlueprintGraph.K2Node_VariableGet Name="K2Node_VariableGet_0"
   VariableReference=(MemberName="IsSpinning")
   CustomProperties Pin (PinId=V1,PinName="IsSpinning",Direction="EGPD_Output",PinType.PinCategory="bool",LinkedTo=(K2Node_IfThenElse_0 D2,),)
End Object
Begin Object Class=/Script/BlueprintGraph.K2Node_IfThenElse Name="K2Node_IfThenElse_0"
   CustomProperties Pin (PinId=D1,PinName="execute",PinType.PinCategory="exec",LinkedTo=(K2Node_Event_1 C1,),)
   CustomProperties Pin (PinId=D2,PinName="Condition",PinType.PinCategory="bool",LinkedTo=(K2Node_VariableGet_0 V1,),)
   CustomProperties Pin (PinId=D3,PinName="then",Direction="EGPD_Output",PinType.PinCategory="exec",LinkedTo=(K2Node_CallFunction_1 E1,),)
   CustomProperties Pin (PinId=D4,PinName="else",Direction="EGPD_Output",PinType.PinCategory="exec",)
End Object
Begin Object Class=/Script/BlueprintGraph.K2Node_CallFunction Name="K2Node_CallFunction_1"
   FunctionReference=(MemberParent=Class'"/Script/Engine.Actor"',MemberName="K2_AddActorLocalRotation")
   CustomProperties Pin (PinId=E1,PinName="execute",PinType.PinCategory="exec",LinkedTo=(K2Node_IfThenElse_0 D3,),)
   CustomProperties Pin (PinId=E2,PinName="then",Direction="EGPD_Output",PinType.PinCategory="exec",)
   CustomProperties Pin (PinId=E3,PinName="DeltaRotation",PinType.PinCategory="struct",DefaultValue="0.0, 45.0, 0.0",)
End Object
End Object
"#;

    #[test]
    fn unity_csharp_transpiles_rotator_and_mover_with_high_coverage() {
        let analysis = analyze_unity_csharp(UNITY_SAMPLE, "Scripts/RotatorAndMover.cs");
        assert_eq!(analysis.namespace.as_deref(), Some("Demo.Gameplay"));
        assert_eq!(analysis.class_name, "RotatorAndMover");
        assert_eq!(analysis.base_class.as_deref(), Some("MonoBehaviour"));
        assert_eq!(analysis.fields.len(), 5);
        assert_eq!(analysis.fields[0].rust_name, "speed");
        assert_eq!(analysis.fields[0].rust_type, "f32");
        assert_eq!(analysis.fields[0].default_expr.as_deref(), Some("5.0_f32"));
        assert_eq!(analysis.fields[2].rust_type, "[f32; 3]");
        assert_eq!(analysis.fields[4].rust_type, "Option<String>");

        let module = transpile_unity_csharp(UNITY_SAMPLE, "Scripts/RotatorAndMover.cs");
        assert_eq!(module.module_name, "rotator_and_mover");
        assert_eq!(module.struct_name, "RotatorAndMover");
        assert_eq!(module.source_kind, SourceKind::UnityCSharp);

        let code = &module.rust_code;
        assert!(code.contains("pub struct RotatorAndMover"));
        assert!(code.contains("impl Default for RotatorAndMover"));
        assert!(code.contains("eprintln!(\"RotatorAndMover initialized\");"));
        assert!(code.contains("if ctx.key_down(\"W\") {"));
        assert!(code.contains("ctx.translate_object(&self.entity, vec3_scale(self.move_dir, self.speed * dt));"));
        assert!(code.contains("ctx.axis(\"Horizontal\")"));
        assert!(code.contains("f32::clamp(h, -1.0_f32, 1.0_f32)"));
        assert!(code.contains("ctx.rotate_object_deg(&self.entity, [0.0_f32, yaw, 0.0_f32]);"));
        assert!(code.contains("// TODO(migrate): GetComponent<Rigidbody>().AddForce(Vector3.up);"));

        assert_eq!(module.todo_lines, 1);
        assert!(module.translated_lines >= 6);
        assert!(
            module.coverage_percent() >= 80.0,
            "expected high coverage, got {:.1}%",
            module.coverage_percent()
        );
    }

    #[test]
    fn unreal_blueprint_t3d_transpiles_begin_play_and_tick() {
        let graph = parse_blueprint_t3d(UNREAL_T3D_SAMPLE);
        assert_eq!(graph.name, "EventGraph");
        assert_eq!(graph.nodes.len(), 6);

        let module = transpile_unreal_blueprint(&graph);
        assert_eq!(module.module_name, "event_graph");
        assert_eq!(module.struct_name, "EventGraph");
        assert_eq!(module.source_kind, SourceKind::UnrealBlueprint);

        let code = &module.rust_code;
        assert!(code.contains("pub is_spinning: bool,"));
        assert!(code.contains("pub fn on_begin_play(&mut self, ctx: &mut dyn PolymourHost)"));
        assert!(code.contains("eprintln!(\"{}\", \"Blueprint Started\".to_string());"));
        assert!(code.contains("pub fn on_tick(&mut self, ctx: &mut dyn PolymourHost, dt: f32)"));
        assert!(code.contains("if self.is_spinning {"));
        assert!(code.contains("ctx.rotate_object_deg(&self.entity, [0.0_f32, 45.0_f32, 0.0_f32]);"));
        assert_eq!(module.todo_lines, 0);
        assert_eq!(module.translated_lines, 3);
        assert!((module.coverage_percent() - 100.0).abs() < 0.01);
    }

    #[test]
    fn unreal_blueprint_json_transpiles_pure_math_and_location() {
        let json = r#"{
            "name": "BP_Floater",
            "variables": [{"name": "Height", "type": "float", "default": "2.5"}],
            "nodes": [
                {
                    "name": "EvTick",
                    "class": "K2Node_Event",
                    "event": "ReceiveTick",
                    "pins": [
                        {"id": "p1", "name": "then", "direction": "out", "category": "exec", "linked_to": [["SetLoc", "p2"]]},
                        {"id": "p_dt", "name": "DeltaSeconds", "direction": "out", "category": "float"}
                    ]
                },
                {
                    "name": "GetH",
                    "class": "K2Node_VariableGet",
                    "variable": "Height",
                    "pins": [{"id": "vh", "name": "Height", "direction": "out", "category": "float"}]
                },
                {
                    "name": "Mul",
                    "class": "K2Node_CallFunction",
                    "function": "Multiply_FloatFloat",
                    "pins": [
                        {"id": "ma", "name": "A", "direction": "in", "category": "float", "linked_to": [["GetH", "vh"]]},
                        {"id": "mb", "name": "B", "direction": "in", "category": "float", "linked_to": [["EvTick", "p_dt"]]},
                        {"id": "mr", "name": "ReturnValue", "direction": "out", "category": "float"}
                    ]
                },
                {
                    "name": "MakeV",
                    "class": "K2Node_CallFunction",
                    "function": "MakeVector",
                    "pins": [
                        {"id": "vx", "name": "X", "direction": "in", "category": "float", "default": "0.0"},
                        {"id": "vy", "name": "Y", "direction": "in", "category": "float", "linked_to": [["Mul", "mr"]]},
                        {"id": "vz", "name": "Z", "direction": "in", "category": "float", "default": "0.0"},
                        {"id": "vr", "name": "ReturnValue", "direction": "out", "category": "struct"}
                    ]
                },
                {
                    "name": "SetLoc",
                    "class": "K2Node_CallFunction",
                    "function": "K2_SetActorLocation",
                    "pins": [
                        {"id": "p2", "name": "execute", "direction": "in", "category": "exec"},
                        {"id": "p3", "name": "NewLocation", "direction": "in", "category": "struct", "linked_to": [["MakeV", "vr"]]}
                    ]
                }
            ]
        }"#;

        let graph = parse_blueprint_json(json).expect("valid blueprint json");
        let module = transpile_unreal_blueprint(&graph);
        assert!(module.rust_code.contains("pub height: f32,"));
        assert!(module.rust_code.contains("height: 2.5_f32,"));
        assert!(module
            .rust_code
            .contains("ctx.set_object_position(&self.entity, [0.0_f32, (self.height * dt), 0.0_f32]);"));
    }

    #[test]
    fn write_migrated_rust_project_creates_complete_crate_and_report() {
        let unity_mod = transpile_unity_csharp(UNITY_SAMPLE, "Scripts/RotatorAndMover.cs");
        let bp_mod = transpile_unreal_blueprint(&parse_blueprint_t3d(UNREAL_T3D_SAMPLE));

        let summary = MigrationSummary {
            source_engine: "Unity + Unreal".to_string(),
            source_project: "/projects/demo".to_string(),
            assets: vec![AssetConversionEntry {
                source_path: "Assets/Scenes/Main.unity".to_string(),
                target_path: "scenes/main.pmr".to_string(),
                kind: "Scene".to_string(),
                status: "Converted".to_string(),
                notes: "12 objects migrated".to_string(),
            }],
            notes: vec!["Verify Rigidbody physics forces manually.".to_string()],
        };

        let tmp = std::env::temp_dir().join(format!(
            "sex3d_migrate_logic_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);

        write_migrated_rust_project(&tmp, "Demo Game", &[unity_mod, bp_mod], &summary)
            .expect("write migrated project");

        let cargo_toml = fs::read_to_string(tmp.join("rust_logic/Cargo.toml")).unwrap();
        let host_rs = fs::read_to_string(tmp.join("rust_logic/src/host.rs")).unwrap();
        let lib_rs = fs::read_to_string(tmp.join("rust_logic/src/lib.rs")).unwrap();
        let unity_rs =
            fs::read_to_string(tmp.join("rust_logic/src/rotator_and_mover.rs")).unwrap();
        let bp_rs = fs::read_to_string(tmp.join("rust_logic/src/event_graph.rs")).unwrap();
        let report = fs::read_to_string(tmp.join("MIGRATION_REPORT.md")).unwrap();

        assert!(cargo_toml.contains("name = \"demo-game\""));
        assert!(host_rs.contains("pub trait PolymourHost"));
        assert!(lib_rs.contains("pub mod rotator_and_mover;"));
        assert!(lib_rs.contains("pub mod event_graph;"));
        assert!(lib_rs.contains("pub fn register_all()"));
        assert!(unity_rs.contains("pub struct RotatorAndMover"));
        assert!(bp_rs.contains("pub struct EventGraph"));
        assert!(report.contains("# Migration Report: Demo Game"));
        assert!(report.contains("Assets/Scenes/Main.unity"));
        assert!(report.contains("src/rotator_and_mover.rs"));
        assert!(report.contains("GetComponent<Rigidbody>().AddForce(Vector3.up);"));

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn unity_lifecycle_methods_and_blueprint_variable_set_else_branch() {
        let cs = r#"
public class PhysicsProbe : MonoBehaviour {
    [SerializeField] private float bounce = 2.0f;
    public Color tint = Color.red;
    public Quaternion rot = Quaternion.identity;

    void Awake() {
        Debug.LogWarning("Awake probe");
    }

    void FixedUpdate() {
        float wave = Mathf.Sin(Time.time) * bounce;
        transform.Translate(0.0f, wave * Time.fixedDeltaTime, 0.0f);
    }

    void OnCollisionEnter(Collision col) {
        Debug.Log("Hit!");
    }
}
"#;
        let m = transpile_unity_csharp(cs, "PhysicsProbe.cs");
        assert!(m.rust_code.contains("pub fn awake(&mut self, ctx: &mut dyn PolymourHost)"));
        assert!(m.rust_code.contains("eprintln!(\"[WARN] Awake probe\");"));
        assert!(m.rust_code.contains("f32::sin(ctx.elapsed_time()) * self.bounce"));
        assert!(m.rust_code.contains("pub fn on_collision_enter(&mut self, ctx: &mut dyn PolymourHost, other: &str)"));
        assert_eq!(m.todo_lines, 0);

        let bp_t3d = r#"
Begin Object Class=/Script/BlueprintGraph.K2Node_Event Name="Ev0"
   EventReference=(MemberName="ReceiveBeginPlay")
   CustomProperties Pin (PinId=P1,PinName="then",Direction="EGPD_Output",PinType.PinCategory="exec",LinkedTo=(Branch0 B1,),)
End Object
Begin Object Class=/Script/BlueprintGraph.K2Node_IfThenElse Name="Branch0"
   CustomProperties Pin (PinId=B1,PinName="execute",PinType.PinCategory="exec",)
   CustomProperties Pin (PinId=B2,PinName="Condition",PinType.PinCategory="bool",DefaultValue="true",)
   CustomProperties Pin (PinId=B3,PinName="then",Direction="EGPD_Output",PinType.PinCategory="exec",LinkedTo=(SetVar0 S1,),)
   CustomProperties Pin (PinId=B4,PinName="else",Direction="EGPD_Output",PinType.PinCategory="exec",LinkedTo=(Print0 PR1,),)
End Object
Begin Object Class=/Script/BlueprintGraph.K2Node_VariableSet Name="SetVar0"
   VariableReference=(MemberName="Counter")
   CustomProperties Pin (PinId=S1,PinName="execute",PinType.PinCategory="exec",)
   CustomProperties Pin (PinId=S2,PinName="Counter",PinType.PinCategory="int",DefaultValue="42",)
   CustomProperties Pin (PinId=S3,PinName="then",Direction="EGPD_Output",PinType.PinCategory="exec",)
End Object
Begin Object Class=/Script/BlueprintGraph.K2Node_CallFunction Name="Print0"
   FunctionReference=(MemberName="PrintString")
   CustomProperties Pin (PinId=PR1,PinName="execute",PinType.PinCategory="exec",)
   CustomProperties Pin (PinId=PR2,PinName="InString",PinType.PinCategory="string",DefaultValue="Fallback",)
End Object
"#;
        let g = parse_blueprint_t3d(bp_t3d);
        let bp = transpile_unreal_blueprint(&g);
        assert!(bp.rust_code.contains("pub counter: i32,"));
        assert!(bp.rust_code.contains("if true {"));
        assert!(bp.rust_code.contains("self.counter = 42;"));
        assert!(bp.rust_code.contains("} else {"));
        assert!(bp.rust_code.contains("eprintln!(\"{}\", \"Fallback\".to_string());"));
        assert_eq!(bp.todo_lines, 0);
    }
}
