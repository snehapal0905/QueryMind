// Things to ask, written from the columns of the dataset in use.
const say = (name) => name.replaceAll('_', ' ')

export function ideas(dataset, prefs) {
  const columns = dataset?.profile?.column_profiles || dataset?.columns_info || []
  const of = (type, max = 1e9) => columns.filter((c) => c.semantic_type === type && c.unique > 1 && c.unique <= max)
  const measure = of('numeric').find((c) => /revenue|sales|amount|price|fare|charges|cost|profit|score|marks|salary/i.test(c.name)) || of('numeric')[0]
  const group = of('categorical', 15)[0] || of('boolean')[0]
  const flag = of('boolean').find((c) => /churn|surviv|default|fraud|pass|left|convert|active/i.test(c.name))
  const time = of('datetime')[0]
  const hi = prefs?.language === 'Hinglish'
  const list = []
  if (flag && group && flag !== group) list.push(hi ? `Kis ${say(group.name)} ka ${say(flag.name)} rate sabse zyada hai?` : `Which ${say(group.name)} has the highest ${say(flag.name)} rate?`)
  if (measure && group) list.push(hi ? `Har ${say(group.name)} ka average ${say(measure.name)} batao` : `Average ${say(measure.name)} by ${say(group.name)}`)
  if (time && measure) list.push(`Why did ${say(measure.name)} change last month?`)
  if (flag) list.push(`Train a model to predict ${say(flag.name)}`)
  list.push('Check my data for problems', 'Make a dashboard')
  list.push(prefs?.role === 'student' ? 'Make a project with report, slides and viva questions' : 'Make a full report')
  return list.slice(0, 6)
}
