//! sFNX's front end: the OpenAI, Anthropic and Responses endpoints over the engine process.
pub mod contract;
pub mod error;
pub mod json;
pub mod literals;
pub mod template;
pub mod tokenizer;
pub mod value;

#[cfg(feature = "python")]
mod python;
