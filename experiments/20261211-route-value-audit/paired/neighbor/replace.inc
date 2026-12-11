else {
        let alt=self.neighbors(&group,&game,&st,k,b,w)?;
        if alt.len()>=2 {
        let mut avg=[0.;8];for j in 0..n{avg[j]=(alt.values().map(|x|x[j] as f64).sum::<f64>() / alt.len() as f64) as f32;}
        if !arm && cluster<4096{
          let e=json!({"cluster":cluster,"field":field,"hero":hero,"group":group,"keys_and_weights":alt,"current":k.to_string(),"avg":avg,"u":u});
          writeln!(WITNESS.get().unwrap().lock().unwrap(),"{e}")?;
        }
        let other=&avg;
